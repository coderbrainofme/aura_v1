"""Paper-live loop that replays bars and logs signals/executions/guardian state."""
from __future__ import annotations

import argparse
import json
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Dict, List

import yaml

from aura.core.enums import OrderStatus, Timeframe
from aura.core.logging_types import LiveExecutionLog
from aura.core.strategy import StrategyContext
from aura.core.types import Side, TradeRecord
from aura.data.ingest import load_ohlcv_csv
from aura.engines.alpha_factory import AlphaFactory, create_strategy
from aura.engines.brain_advisor import BrainAdvisor
from aura.engines.guardian import GuardianEngine
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.risk.guardian_config import GuardianConfig, default_guardian_config
from aura.risk.portfolio import Portfolio
from aura.risk.position_sizer import atr_position_size
from aura.risk.risk_config import RiskConfig, default_gold_risk_config
from scripts.reconcile_day import run_reconciliation


def _parse_date(value: str) -> date:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.date()


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(path: Path) -> dict:
    data = _load_yaml(path)
    mode = data.get("mode", "paper").lower()
    if mode != "paper":
        raise ValueError("run_live_paper only supports mode='paper' for now.")
    return data


def build_strategies(cfg: dict, symbol: str, timeframe: str):
    entries = cfg.get("strategies")
    if not entries:
        from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy

        return [RsiMeanReversionStrategy(symbol=symbol, timeframe=timeframe)]
    strategies = []
    for item in entries:
        params = dict(item.get("params", {}))
        params.setdefault("symbol", symbol)
        params.setdefault("timeframe", timeframe)
        strategies.append(create_strategy(item["name"], **params))
    return strategies


def build_brain(cfg: dict | None, base_dir: Path) -> tuple[BrainAdvisor | None, BrainStreamLogger | None]:
    if not cfg or not cfg.get("enabled"):
        return None, None
    model_path = cfg.get("model_path")
    metadata_path = cfg.get("metadata_path")
    stream_path = cfg.get("log_path", "logs/brain_stream.jsonl")
    def resolve(raw: str | None) -> Path | None:
        if not raw:
            return None
        p = Path(raw)
        return p if p.is_absolute() else (base_dir / p).resolve()

    advisor = BrainAdvisor(
        model_path=str(resolve(model_path)) if model_path else None,
        metadata_path=str(resolve(metadata_path)) if metadata_path else None,
        mode=cfg.get("mode", "off"),
    )
    stream_logger = BrainStreamLogger(resolve(stream_path)) if cfg.get("mode") != "off" else None
    return advisor, stream_logger


def hash_features(values: Dict[str, object]) -> str:
    return hex(hash(tuple(sorted(values.items()))))[2:]


class PaperLogger:
    def __init__(self, symbol: str, trade_date: date) -> None:
        base = Path("logs") / "live" / symbol
        base.mkdir(parents=True, exist_ok=True)
        stem = trade_date.isoformat()
        self.signal_path = base / f"{stem}_signals.jsonl"
        self.guardian_path = base / f"{stem}_guardian.jsonl"
        self.exec_path = base / f"{stem}_executions.jsonl"
        self.portfolio_path = base / f"{stem}_portfolio.jsonl"

    def _append(self, path: Path, payload: dict) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")

    def log_signal(self, payload: dict) -> None:
        self._append(self.signal_path, payload)

    def log_guardian(self, payload: dict) -> None:
        self._append(self.guardian_path, payload)

    def log_execution(self, log: LiveExecutionLog) -> None:
        payload = {
            "bar_time": log.bar_time.isoformat(),
            "symbol": log.symbol,
            "timeframe": log.timeframe,
            "features_hash": log.features_hash,
            "signal_id": log.signal_id,
            "order_id": log.order_id,
            "side": log.side,
            "size": log.size,
            "entry_price": log.entry_price,
            "exit_price": log.exit_price,
            "pnl": log.pnl,
            "latency_ms": log.latency_ms,
            "slippage_bps": log.slippage_bps,
            "meta": log.meta,
        }
        self._append(self.exec_path, payload)

    def log_portfolio(self, payload: dict) -> None:
        self._append(self.portfolio_path, payload)


class BrainStreamLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, payload: dict) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")


def _strategy_label(signal, default_name: str) -> str:
    if signal.meta and signal.meta.get("strategy_name"):
        return signal.meta["strategy_name"]
    return default_name


def run_paper_day(
    candles: List,
    *,
    factory: AlphaFactory,
    decoders: ProgrammaticDecoderEngine,
    portfolio: Portfolio,
    guardian: GuardianEngine,
    risk_cfg: RiskConfig,
    hold_bars: int,
    logger: PaperLogger,
    brain_advisor: BrainAdvisor | None,
    brain_logger: BrainStreamLogger | None,
    symbol: str,
    timeframe: str,
    open_trades: Dict[str, dict],
    starting_index: int,
) -> int:
    bar_index = starting_index
    tf_value = timeframe

    for candle in candles:
        features = decoders.update_streaming(candle)
        if features is None:
            bar_index += 1
            continue

        def context_provider(strategy) -> StrategyContext:
            name = getattr(strategy, "name", strategy.__class__.__name__)
            state = open_trades.get(name)
            side = "flat"
            size = 0.0
            if state:
                trade = state["trade"]
                side = "long" if trade.side == Side.LONG else "short"
                size = float(trade.size)
            return StrategyContext(
                symbol=symbol,
                timeframe=tf_value,
                position_side=side,
                position_size=size,
                equity=portfolio.equity,
            )

        signals = factory.on_bar(candle, features, context_provider)
        for signal in signals:
            strategy_name = _strategy_label(signal, signal.id)
            logger.log_signal(
                {
                    "time": candle.time.isoformat(),
                    "strategy": strategy_name,
                    "side": signal.side,
                    "confidence": signal.confidence,
                    "reason": signal.reason,
                }
            )

            decision, events = guardian.assess_signal(signal, candle.time, portfolio, strategy_name=strategy_name)
            for event in events:
                logger.log_guardian(event)
            if not decision.allow_entry:
                logger.log_guardian(
                    {
                        "time": candle.time.isoformat(),
                        "type": "veto",
                        "state": decision.state.value,
                        "reason": decision.reason,
                        "strategy_name": strategy_name,
                    }
                )
                continue

            atr_value = float(features.values.get("pa.atr") or 0.0)
            size_hint = atr_position_size(portfolio.equity, risk_cfg, atr_value, pip_value=10.0)
            size_hint *= decision.size_multiplier
            brain_info = {"mode": "off"}
            if brain_advisor:
                strat_context = StrategyContext(
                    symbol=symbol,
                    timeframe=timeframe,
                    position_side="flat",
                    position_size=0.0,
                    equity=portfolio.equity,
                )
                try:
                    brain_info = brain_advisor.predict(features, strat_context, strategy_name)
                    if brain_logger:
                        brain_logger.log(
                            {
                                "time": candle.time.isoformat(),
                                "symbol": symbol,
                                "strategy": strategy_name,
                                **brain_info,
                            }
                        )
                    if brain_info.get("mode") == "size_bias":
                        size_hint *= max(0.1, min(float(brain_info.get("size_bias", 1.0)), 2.0))
                except Exception as exc:  # pragma: no cover
                    brain_info = {"mode": "off", "notes": f"brain_error: {exc}"}
            if size_hint <= 0:
                continue

            notional = size_hint * float(candle.close)
            if not portfolio.can_open(symbol, notional, risk_cfg):
                logger.log_guardian(
                    {
                        "time": candle.time.isoformat(),
                        "type": "risk_rejection",
                        "reason": portfolio.last_denial_reason() or "risk_constraint",
                        "strategy_name": strategy_name,
                    }
                )
                continue

            portfolio.open_position(symbol, signal.side, size_hint, float(candle.close))
            trade_record = TradeRecord(
                signal_id=uuid.uuid4(),
                symbol=symbol,
                side=Side.LONG if signal.side == "long" else Side.SHORT,
                status=OrderStatus.OPEN,
                size=size_hint,
                entry_price=candle.close,
                exit_price=None,
                pnl=None,
                bar_time=candle.time,
                entry_time=candle.time,
                exit_time=None,
                timeframe=candle.timeframe,
                source="PAPER_LIVE_LOOP",
                context={"strategy_name": strategy_name, "reason": signal.reason},
            )
            open_trades[strategy_name] = {
                "trade": trade_record,
                "entry_index": bar_index,
                "features_hash": hash_features(features.values),
                "brain": brain_info,
            }

        for strategy_name, state in list(open_trades.items()):
            if (bar_index - state["entry_index"]) >= hold_bars:
                closed_trade, realized = _close_trade(state["trade"], candle, portfolio, risk_cfg)
                events = guardian.update_on_trade(portfolio, closed_trade)
                for event in events:
                    logger.log_guardian(event)
                logger.log_execution(
                    LiveExecutionLog(
                        bar_time=closed_trade.bar_time,
                        symbol=symbol,
                        timeframe=tf_value,
                        features_hash=state["features_hash"],
                        signal_id=str(closed_trade.signal_id),
                        order_id=str(uuid.uuid4()),
                        side=closed_trade.side.value.lower(),
                        size=float(closed_trade.size),
                        entry_price=float(closed_trade.entry_price),
                        exit_price=float(candle.close),
                        pnl=realized,
                        latency_ms=None,
                        slippage_bps=risk_cfg.slippage_bps,
                        meta={"strategy_name": strategy_name},
                    )
                )
                del open_trades[strategy_name]

        portfolio.mark_to_market({symbol: float(candle.close)})
        logger.log_portfolio(
            {
                "time": candle.time.isoformat(),
                "equity": portfolio.equity,
                "cash": portfolio.cash,
                "open_positions": len(portfolio.open_positions),
            }
        )

        bar_index += 1

    return bar_index


def _close_trade(
    trade: TradeRecord,
    candle,
    portfolio: Portfolio,
    risk_cfg: RiskConfig,
) -> tuple[TradeRecord, float]:
    exit_price = float(candle.close)
    realized = portfolio.close_position(trade.symbol, exit_price, risk_cfg)
    closed_trade = trade.model_copy(
        update={
            "exit_price": candle.close,
            "exit_time": candle.time,
            "status": OrderStatus.CLOSED,
            "pnl": Decimal(str(realized)),
        }
    )
    return closed_trade, realized


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the paper-live loop over historical data.")
    parser.add_argument("--config", default="config/live_paper_gold.yaml", help="YAML config for the session.")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    symbol = cfg["symbol"].upper()
    timeframe = cfg["timeframe"]
    hold_bars = int(cfg.get("hold_bars", 5))
    start = _parse_date(cfg["start"])
    end = _parse_date(cfg["end"])

    base_dir = Path(args.config).resolve().parent
    risk_cfg = RiskConfig(**cfg["risk"]) if cfg.get("risk") else default_gold_risk_config()
    guardian_cfg = GuardianConfig(**cfg["guardian"]) if cfg.get("guardian") else default_guardian_config()
    strategies = build_strategies(cfg, symbol, timeframe)
    brain_advisor, brain_logger = build_brain(cfg.get("brain"), base_dir)
    factory = AlphaFactory(strategies)
    decoders = ProgrammaticDecoderEngine()
    portfolio = Portfolio(
        cash=risk_cfg.starting_equity,
        equity=risk_cfg.starting_equity,
    )
    portfolio.max_equity = risk_cfg.starting_equity

    guardian = GuardianEngine(guardian_cfg, starting_equity=risk_cfg.starting_equity)
    open_trades: Dict[str, dict] = {}

    tf_enum = Timeframe(timeframe)
    candles = load_ohlcv_csv(Path("data") / "raw" / symbol / f"{tf_enum.value}.csv", symbol=symbol, timeframe=tf_enum)
    by_day: Dict[date, List] = {}
    for candle in candles:
        candle_date = candle.time.date()
        if start <= candle_date <= end:
            by_day.setdefault(candle_date, []).append(candle)

    if not by_day:
        raise SystemExit("No candles available for requested range.")

    bar_index = 0
    for trade_date in sorted(by_day):
        logger = PaperLogger(symbol, trade_date)
        bar_index = run_paper_day(
            by_day[trade_date],
            factory=factory,
            decoders=decoders,
            portfolio=portfolio,
            guardian=guardian,
            risk_cfg=risk_cfg,
            hold_bars=hold_bars,
            logger=logger,
             brain_advisor=brain_advisor,
             brain_logger=brain_logger,
            symbol=symbol,
            timeframe=timeframe,
            open_trades=open_trades,
            starting_index=bar_index,
        )
        report_path = run_reconciliation(symbol, timeframe, trade_date.isoformat(), None)
        print(f"Completed paper session for {trade_date}. Reconciliation -> {report_path}")

    if open_trades:
        final_date = max(by_day)
        logger = PaperLogger(symbol, final_date)
        last_candle = by_day[final_date][-1]
        forced = 0
        for strategy_name, state in list(open_trades.items()):
            closed_trade, realized = _close_trade(state["trade"], last_candle, portfolio, risk_cfg)
            events = guardian.update_on_trade(portfolio, closed_trade)
            for event in events:
                logger.log_guardian(event)
            logger.log_execution(
                LiveExecutionLog(
                    bar_time=closed_trade.bar_time,
                    symbol=symbol,
                    timeframe=timeframe,
                    features_hash=state["features_hash"],
                    signal_id=str(closed_trade.signal_id),
                    order_id=str(uuid.uuid4()),
                    side=closed_trade.side.value.lower(),
                    size=float(closed_trade.size),
                    entry_price=float(closed_trade.entry_price),
                    exit_price=float(last_candle.close),
                    pnl=realized,
                    latency_ms=None,
                    slippage_bps=risk_cfg.slippage_bps,
                    meta={"strategy_name": strategy_name},
                )
            )
            del open_trades[strategy_name]
            forced += 1
        print(f"Forced flat {forced} strategies at end of range.")


if __name__ == "__main__":
    main()
