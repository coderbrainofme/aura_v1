"""Run a single GOLD paper-live session for a specific date."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict

from aura.core.enums import Timeframe
from aura.core.logging_types import LiveExecutionLog
from aura.data.ingest import load_ohlcv_csv
from aura.engines.alpha_factory import AlphaFactory
from aura.engines.guardian import GuardianEngine
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.risk.portfolio import Portfolio
from aura.risk.risk_config import RiskConfig, default_gold_risk_config
from aura.risk.guardian_config import GuardianConfig, default_guardian_config

from scripts import run_live_paper as base


def _parse_date(raw: str) -> datetime.date:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return dt.date()


def run_paper_session(config_path: Path, trade_date: datetime.date) -> Dict[str, object]:
    cfg = base.load_config(config_path)
    mode = cfg.get("mode", "paper").lower()
    if mode != "paper":
        raise ValueError("live execution is not implemented yet; mode must remain 'paper'.")
    symbol = cfg["symbol"].upper()
    timeframe = cfg["timeframe"]
    hold_bars = int(cfg.get("hold_bars", 6))
    risk_cfg = RiskConfig(**cfg["risk"]) if cfg.get("risk") else default_gold_risk_config()
    guardian_cfg = GuardianConfig(**cfg["guardian"]) if cfg.get("guardian") else default_guardian_config()
    strategies = base.build_strategies(cfg, symbol, timeframe)
    brain_advisor, brain_logger = base.build_brain(cfg.get("brain"), config_path.parent)

    data_root = Path(cfg.get("data_root", "data/raw"))
    if not data_root.is_absolute():
        data_root = (config_path.parent / data_root).resolve()
    tf_enum = Timeframe(timeframe)
    candles = load_ohlcv_csv(data_root / symbol / f"{tf_enum.value}.csv", symbol=symbol, timeframe=tf_enum)
    day_candles = [c for c in candles if c.time.date() == trade_date]
    if not day_candles:
        raise ValueError(f"No candles for {symbol} {timeframe} on {trade_date}")

    factory = AlphaFactory(strategies)
    decoders = ProgrammaticDecoderEngine()
    portfolio = Portfolio(
        cash=risk_cfg.starting_equity,
        equity=risk_cfg.starting_equity,
    )
    portfolio.max_equity = risk_cfg.starting_equity

    guardian = GuardianEngine(guardian_cfg, starting_equity=risk_cfg.starting_equity)
    logger = base.PaperLogger(symbol, trade_date)
    open_trades: Dict[str, dict] = {}
    start_closed = portfolio.closed_pnl
    base.run_paper_day(
        day_candles,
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
        starting_index=0,
    )

    forced = 0
    if open_trades:
        last_candle = day_candles[-1]
        for strategy_name, state in list(open_trades.items()):
            closed_trade, realized = base._close_trade(state["trade"], last_candle, portfolio, risk_cfg)
            guardian_events = guardian.update_on_trade(portfolio, closed_trade)
            for event in guardian_events:
                logger.log_guardian(event)
            logger.log_execution(
                LiveExecutionLog(
                    bar_time=closed_trade.bar_time,
                    symbol=symbol,
                    timeframe=timeframe,
                    features_hash=state["features_hash"],
                    signal_id=str(closed_trade.signal_id),
                    order_id=str(closed_trade.id),
                    side=closed_trade.side.value.lower(),
                    size=float(closed_trade.size),
                    entry_price=float(closed_trade.entry_price),
                    exit_price=float(closed_trade.exit_price or last_candle.close),
                    pnl=realized,
                    latency_ms=None,
                    slippage_bps=risk_cfg.slippage_bps,
                    meta={"strategy_name": strategy_name},
                )
            )
            del open_trades[strategy_name]
            forced += 1
    day_pnl = portfolio.closed_pnl - start_closed
    return {
        "date": trade_date.isoformat(),
        "symbol": symbol,
        "timeframe": timeframe,
        "paper_pnl": day_pnl,
        "forced_flat": forced,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GOLD paper-live session for a day.")
    parser.add_argument("--config", default="config/live_paper_gold.yaml")
    parser.add_argument("--date", required=True, help="Trading date YYYY-MM-DD")
    parser.add_argument("--out", help="Optional JSON output path")
    args = parser.parse_args()

    summary = run_paper_session(Path(args.config), _parse_date(args.date))
    print(json.dumps(summary, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
