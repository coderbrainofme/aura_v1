"""
Engine 3: Backtest Engine (unified Pass 1 + Pass 2 harness).

This engine now consumes BacktestConfig objects and emits BacktestResult
records so PhaseRunner can orchestrate discovery vs clinical passes.
"""
from __future__ import annotations

import math
import random
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence
from uuid import uuid4

import numpy as np
import pandas as pd

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.enums import OrderStatus, Timeframe
from aura.core.logging_types import BacktestExecutionLog
from aura.core.results import BacktestResult
from aura.core.strategy import SovereignSignal, Strategy, StrategyContext
from aura.core.types import AlphaMiningResult, Candle, Side, TradeRecord
from aura.data.cerberus import validate_and_clean
from aura.engines.alpha_miner import AlphaMinerEngine
from aura.engines.alpha_factory.engine import AlphaFactory
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy
from aura.engines.brain_advisor import BrainAdvisor
from aura.engines.guardian import GuardianEngine
from aura.engines.macro_regime import HeliosEngine
from aura.engines.news_nlp import NewsNLPEngine
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.engines.visual_cnn import VisualCNNEngine
from aura.risk.guardian_config import GuardianConfig, default_guardian_config
from aura.risk.portfolio import Portfolio
from aura.risk.position_sizer import atr_position_size
from aura.risk.risk_config import RiskConfig, default_gold_risk_config

DEFAULT_GOLD_PIP_VALUE = 10.0


class BacktestEngine:
    """Unified Pass 1 + Pass 2 + Pass 3 backtest harness."""

    def __init__(
        self,
        alpha_miner: AlphaMinerEngine,
        programmatic_decoders: ProgrammaticDecoderEngine,
        *,
        visual_cnn: Optional[VisualCNNEngine] = None,
        news_engine: Optional[NewsNLPEngine] = None,
        helios_engine: Optional[HeliosEngine] = None,
        hold_bars: int = 10,
        cerberus_mode: str = "research",
        cnn_lookback: int = 60,
        brain_advisor: Optional[BrainAdvisor] = None,
        cnn_render_mode: str = "all",
    ) -> None:
        self.alpha_miner = alpha_miner
        self.programmatic_decoders = programmatic_decoders
        self.visual_cnn = visual_cnn
        self.news_engine = news_engine
        self.helios_engine = helios_engine
        self.hold_bars = hold_bars
        self.cerberus_mode = cerberus_mode
        self.cnn_lookback = cnn_lookback
        self.cnn_render_mode = cnn_render_mode  # "all" or "setups"

        self.trade_log: List[TradeRecord] = []
        self.alpha_mining_results: List[AlphaMiningResult] = []
        self.signal_log: List[SovereignSignal] = []
        self.last_result: Optional[BacktestResult] = None
        self.brain_advisor = brain_advisor
        self.brain_log: List[Dict[str, Any]] = []

    def run(
        self,
        config: BacktestConfig,
        strategies: Optional[List[Strategy]],
        risk_config: RiskConfig,
        guardian_config: GuardianConfig,
        *,
        chaos_seed: Optional[int] = None,
    ) -> BacktestResult:
        """Execute a backtest for the provided configuration."""
        timeframe = Timeframe(config.timeframe)
        candles = self._prepare_candles(config, timeframe)
        if not candles:
            raise ValueError("No candles available for config window.")

        self.signal_log = []
        if hasattr(self.programmatic_decoders, "_history"):
            self.programmatic_decoders._history.clear()

        strategy_list = strategies or [self._default_strategy(config.symbol, config.timeframe)]
        factory = AlphaFactory(strategy_list)
        risk_cfg = risk_config or default_gold_risk_config()
        guardian_cfg = guardian_config or default_guardian_config()
        chaos_rng = self._build_chaos_rng(config, chaos_seed)
        candles = self._apply_start_offset(candles, chaos_rng)

        cleaned_candles, validation = validate_and_clean(
            candles,
            symbol=config.symbol,
            timeframe=timeframe.value,
            mode=self.cerberus_mode,
        )
        if validation.quarantined:
            raise ValueError(f"Cerberus quarantined dataset: {validation.summary()}")

        simulation_result = self._simulate_stream(
            config=config,
            candles=cleaned_candles,
            factory=factory,
            risk_cfg=risk_cfg,
            guardian_cfg=guardian_cfg,
            chaos_rng=chaos_rng,
        )
        self.trade_log = list(simulation_result.trades)
        self.last_result = simulation_result
        return simulation_result

    def run_backtest(
        self,
        config: BacktestConfig,
        strategies: Optional[List[Strategy]],
        risk_config: RiskConfig,
        guardian_config: GuardianConfig,
        *,
        chaos_seed: Optional[int] = None,
    ) -> BacktestResult:
        """Compatibility helper that also runs AlphaMiner."""
        result = self.run(config, strategies, risk_config, guardian_config, chaos_seed=chaos_seed)
        self.run_pass_2()
        return result

    def run_pass_2(self) -> List[AlphaMiningResult]:
        """Runs the Alpha Mining Engine on losing trades from the last run."""

        print("Running Pass 2: Alpha Mining on Losers")
        self.alpha_mining_results = []

        losing_trades = [trade for trade in self.trade_log if trade.pnl is not None and trade.pnl < 0]
        print(f"Found {len(losing_trades)} losing trades for Alpha Mining.")

        for trade in losing_trades:
            context = trade.context or {}
            results = self.alpha_miner.run(trade, context)
            self.alpha_mining_results.extend(results)

        print(f"Pass 2 completed. Total alpha mining results: {len(self.alpha_mining_results)}")
        return self.alpha_mining_results

    def run_pass_3(self) -> None:
        """
        Pass 3: News & Macro Context Analysis.
        
        In a full implementation, this would re-simulate the Alpha Mining results
        with News filters active to see which 'fixes' survive macro events.
        
        For v1 structure: We log the intent and access the news/helios engines.
        """
        print("Running Pass 3: News & Macro Context Analysis")
        if not self.news_engine or not self.helios_engine:
            print("Skipping Pass 3: NewsNLPEngine or HeliosEngine not available.")
            return

        # Conceptual implementation:
        # 1. For each alpha mined result, check the timestamp.
        # 2. Fetch macro context for that time.
        # 3. Tag the result with macro regime (RISK_ON/OFF).
        
        print(f"analyzing {len(self.alpha_mining_results)} alpha candidates for macro sensitivity...")
        # Logic to come in future updates
        print("Pass 3 completed (Structural Placeholder).")

    # --- Core Simulation Helpers -------------------------------------------------
    def _simulate_stream(
        self,
        *,
        config: BacktestConfig,
        candles: Sequence[Candle],
        factory: AlphaFactory,
        risk_cfg: RiskConfig,
        guardian_cfg: GuardianConfig,
        chaos_rng: Optional[random.Random],
    ) -> BacktestResult:
        portfolio = Portfolio(
            cash=risk_cfg.starting_equity,
            equity=risk_cfg.starting_equity,
            open_positions={},
            closed_pnl=0.0,
            max_equity=risk_cfg.starting_equity,
        )
        guardian = GuardianEngine(guardian_cfg, starting_equity=risk_cfg.starting_equity)

        risk_violations: List[str] = []
        equity_curve: List[tuple[datetime, float]] = []
        last_prices: Dict[str, float] = {}
        trades: List[TradeRecord] = []
        guardian_events: List[Dict[str, str]] = []
        execution_logs: List[BacktestExecutionLog] = []

        open_trades: Dict[str, TradeRecord] = {}
        trade_open_indices: Dict[str, int] = {}

        for i, current_candle in enumerate(candles):
            feature_vector = self.programmatic_decoders.update_streaming(current_candle)
            if feature_vector is None:
                continue
            
            # --- Helios / Macro Update ---
            macro_context = {}
            if self.helios_engine:
                # In real pass 3, we would fetch real macro data here
                macro_context = self.helios_engine.get_macro_context(current_candle, feature_vector.values)

            last_prices[current_candle.symbol] = float(current_candle.close)
            window_start = max(0, i - max(self.programmatic_decoders.rsi_period + 5, self.cnn_lookback))
            historical_window = candles[window_start : i + 1]
            news_features = self._news_features(current_candle.time, current_candle.symbol)
            cnn_context = self._cnn_features(historical_window, feature_vector.values)

            for strat_name, open_trade in list(open_trades.items()):
                if (i - trade_open_indices[strat_name]) >= self.hold_bars:
                    closed_trade, exec_log = self._close_trade(
                        open_trade,
                        current_candle,
                        portfolio,
                        guardian,
                        guardian_events,
                        risk_cfg,
                        chaos_rng,
                        timeframe=config.timeframe,
                    )
                    trades.append(closed_trade)
                    execution_logs.append(exec_log)
                    del open_trades[strat_name]
                    del trade_open_indices[strat_name]

            def context_provider(strategy: Strategy) -> StrategyContext:
                strat_name = getattr(strategy, "name", strategy.__class__.__name__)
                active = open_trades.get(strat_name)
                position_side = self._position_label(active)
                position_size = float(active.size) if active else 0.0
                return StrategyContext(
                    symbol=current_candle.symbol,
                    timeframe=current_candle.timeframe.value,
                    position_side=position_side,
                    position_size=position_size,
                    equity=portfolio.equity,
                    extra={**macro_context, **news_features} # Inject Macro/News
                )

            signals = factory.on_bar(current_candle, feature_vector, context_provider)
            self.signal_log.extend(signals)

            for signal in signals:
                strat_name = signal.meta.get("strategy_name") if signal.meta else None
                strat_name = strat_name or "anonymous_strategy"
                if strat_name in open_trades:
                    continue
                success = self._attempt_entry(
                    signal,
                    current_candle,
                    feature_vector,
                    news_features,
                    cnn_context,
                    portfolio,
                    guardian,
                    guardian_events,
                    risk_violations,
                    risk_cfg,
                    strategy_name=strat_name,
                    bar_index=i,
                )
                if success:
                    trade, entry_index = success
                    # Tag trade with macro context for analysis
                    if trade.context:
                        trade.context["macro"] = self._to_serializable(macro_context)
                    
                    open_trades[strat_name] = trade
                    trade_open_indices[strat_name] = entry_index

            portfolio.mark_to_market(last_prices)
            equity_curve.append((current_candle.time, portfolio.equity))

        for strat_name, open_trade in list(open_trades.items()):
            closed_trade, exec_log = self._close_trade(
                open_trade,
                candles[-1],
                portfolio,
                guardian,
                guardian_events,
                risk_cfg,
                chaos_rng,
                timeframe=config.timeframe,
            )
            trades.append(closed_trade)
            execution_logs.append(exec_log)
            portfolio.mark_to_market(last_prices)
            equity_curve.append((candles[-1].time, portfolio.equity))

        max_drawdown = self._compute_max_drawdown(equity_curve)
        sharpe, sortino = self._compute_sharpe_sortino(equity_curve)

        return BacktestResult(
            config=config,
            trades=trades,
            equity_curve=equity_curve,
            max_drawdown_pct=max_drawdown,
            sharpe=sharpe,
            sortino=sortino,
            risk_violations=risk_violations,
            guardian_events=guardian_events,
            execution_logs=execution_logs,
        )

    def _attempt_entry(
        self,
        signal: SovereignSignal,
        candle: Candle,
        features,
        news_features,
        cnn_context,
        portfolio: Portfolio,
        guardian: GuardianEngine,
        guardian_events: List[Dict[str, str]],
        risk_violations: List[str],
        risk_cfg: RiskConfig,
        *,
        strategy_name: str,
        bar_index: int,
    ) -> Optional[tuple[TradeRecord, int]]:
        side_enum = self._signal_side_to_enum(signal.side)
        if side_enum is None or side_enum == Side.NONE:
            return None

        decision, decision_events = guardian.assess_signal(
            signal,
            candle.time,
            portfolio,
            strategy_name=strategy_name,
        )
        for event in decision_events:
            guardian_events.append(event)
        if not decision.allow_entry:
            guardian_events.append(
                {
                    "time": candle.time.isoformat(),
                    "state": decision.state.value,
                    "type": "veto",
                    "reason": decision.reason,
                    "strategy_name": strategy_name,
                }
            )
            return None

        atr_value = features.values.get("pa.atr")
        atr_float = float(atr_value) if atr_value is not None else 0.0
        if isinstance(atr_float, float) and np.isnan(atr_float):
            atr_float = 0.0
        risk_cash = portfolio.equity * (risk_cfg.risk_per_trade_pct / 100.0)
        size_hint = atr_position_size(
            portfolio.equity,
            risk_cfg,
            atr_float,
            pip_value=DEFAULT_GOLD_PIP_VALUE,
        )
        size_hint *= decision.size_multiplier
        brain_info: Dict[str, Any] = {"mode": "off"}
        if self.brain_advisor:
            strat_context = StrategyContext(
                symbol=candle.symbol,
                timeframe=candle.timeframe.value,
                position_side="flat",
                position_size=0.0,
                equity=portfolio.equity,
            )
            try:
                brain_info = self.brain_advisor.predict(features, strat_context, strategy_name)
                self.brain_log.append(
                    {
                        "time": candle.time.isoformat(),
                        "symbol": candle.symbol,
                        "strategy": strategy_name,
                        **brain_info,
                    }
                )
                if brain_info.get("mode") == "size_bias":
                    size_bias = float(brain_info.get("size_bias", 1.0))
                    size_hint *= max(0.1, min(size_bias, 2.0))
            except Exception as exc:  # pragma: no cover - defensive
                brain_info = {"mode": "off", "notes": f"brain_error: {exc}"}

        if size_hint <= 0:
            return None

        notional = size_hint * float(candle.close)
        if not portfolio.can_open(candle.symbol, notional, risk_cfg):
            reason = portfolio.last_denial_reason() or "risk_constraints"
            risk_violations.append(f"{candle.time.isoformat()} - {reason}")
            return None

        portfolio.open_position(candle.symbol, signal.side, size_hint, float(candle.close))
        context = {
            "features": self._to_serializable(features.values),
            "news": self._to_serializable(news_features),
            "cnn": self._to_serializable(cnn_context),
            "strategy_name": strategy_name,
            "guardian_state": decision.state.value,
            "guardian_reason": decision.reason,
            "guardian_consecutive_losses": guardian.consecutive_losses,
            "guardian_size_multiplier": decision.size_multiplier,
            "portfolio": {
                "equity": portfolio.equity,
                "cash": portfolio.cash,
                "open_positions": len(portfolio.open_positions),
                "max_equity": portfolio.max_equity,
                "current_drawdown_pct": portfolio.current_drawdown_pct(),
            },
            "risk": {
                "risk_per_trade_cash": risk_cash,
                "size_hint": size_hint,
                "notional": notional,
            },
            "signal": {
                "id": signal.id,
                "reason": signal.reason,
                "confidence": signal.confidence,
                "meta": signal.meta,
            },
            "brain": brain_info,
        }
        trade = TradeRecord(
            id=uuid4(),
            signal_id=uuid4(),
            symbol=candle.symbol,
            side=side_enum,
            status=OrderStatus.OPEN,
            size=size_hint,
            entry_price=candle.close,
            exit_price=None,
            pnl=None,
            bar_time=candle.time,
            entry_time=candle.time,
            exit_time=None,
            timeframe=candle.timeframe,
            source="BACKTEST_ENGINE_PASS1",
            context=context,
        )
        return trade, bar_index

    def _close_trade(
        self,
        open_trade: TradeRecord,
        candle: Candle,
        portfolio: Portfolio,
        guardian: GuardianEngine,
        guardian_events: List[Dict[str, str]],
        risk_cfg: RiskConfig,
        chaos_rng: Optional[random.Random],
        *,
        timeframe: str,
    ) -> tuple[TradeRecord, BacktestExecutionLog]:
        exit_price = candle.close
        realized_pnl = portfolio.close_position(open_trade.symbol, float(exit_price), risk_cfg)
        realized_pnl = self._apply_chaos_penalty(open_trade, float(exit_price), realized_pnl, portfolio, chaos_rng)
        closed_trade = open_trade.model_copy(
            update={
                "exit_price": exit_price,
                "exit_time": candle.time,
                "status": OrderStatus.CLOSED,
                "pnl": Decimal(str(realized_pnl)),
            }
        )
        state_events = guardian.update_on_trade(portfolio, closed_trade)
        guardian_events.extend(state_events)
        exec_log = BacktestExecutionLog(
            bar_time=open_trade.bar_time,
            symbol=open_trade.symbol,
            timeframe=timeframe,
            signal_id=str(open_trade.signal_id),
            side=open_trade.side.value.lower(),
            size=float(open_trade.size),
            entry_price=float(open_trade.entry_price),
            exit_price=float(exit_price),
            pnl=float(closed_trade.pnl or 0.0),
            meta=open_trade.context,
        )
        return closed_trade, exec_log

    def _apply_chaos_penalty(
        self,
        trade: TradeRecord,
        exit_price: float,
        realized_pnl: float,
        portfolio: Portfolio,
        chaos_rng: Optional[random.Random],
    ) -> float:
        if chaos_rng is None:
            return realized_pnl
        extra_bps = chaos_rng.uniform(0.0, 2.0)
        penalty = (abs(float(trade.entry_price)) + abs(exit_price)) * trade.size * (extra_bps / 10_000.0)
        if penalty <= 0:
            return realized_pnl
        portfolio.cash -= penalty
        portfolio.closed_pnl -= penalty
        return realized_pnl - penalty

    # --- Utility helpers --------------------------------------------------------
    def _prepare_candles(self, config: BacktestConfig, timeframe: Timeframe) -> List[Candle]:
        if config.candles is None:
            raise ValueError("BacktestConfig.candles must be provided.")
        candles = self._to_candles(config.candles, timeframe)
        return [c for c in candles if config.start <= c.time <= config.end]

    def _to_candles(self, data: Sequence[Candle] | pd.DataFrame, timeframe: Timeframe) -> List[Candle]:
        if isinstance(data, pd.DataFrame):
            candles: List[Candle] = []
            for _, row in data.iterrows():
                candles.append(
                    Candle(
                        symbol=row.get("symbol", "XAUUSD"),
                        timeframe=timeframe,
                        time=row["time"],
                        open=Decimal(str(row["open"])),
                        high=Decimal(str(row["high"])),
                        low=Decimal(str(row["low"])),
                        close=Decimal(str(row["close"])),
                        volume=float(row["volume"]),
                    )
                )
            return candles
        return list(data)

    def _apply_start_offset(self, candles: Sequence[Candle], chaos_rng: Optional[random.Random]) -> List[Candle]:
        if chaos_rng is None or len(candles) < 50:
            return list(candles)
        max_offset = min(10, len(candles) // 20)
        if max_offset <= 0:
            return list(candles)
        offset = chaos_rng.randint(0, max_offset)
        return list(candles[offset:])

    def _build_chaos_rng(self, config: BacktestConfig, chaos_seed: Optional[int]) -> Optional[random.Random]:
        if chaos_seed is not None:
            return random.Random(chaos_seed)
        if config.phase == BacktestPhase.CLINICAL and config.seed is not None:
            return random.Random(config.seed)
        return None

    def _news_features(self, ts: datetime, symbol: str) -> Dict[str, Any]:
        if not self.news_engine:
            return {}
        return self.news_engine.get_news_features(ts, symbol)

    def _cnn_features(self, historical_window: Sequence[Candle], feature_values: Dict[str, Any]) -> Dict[str, Any]:
        if not self.visual_cnn or len(historical_window) < self.cnn_lookback:
            return {}
        window_df = pd.DataFrame(
            [
                {
                    "time": c.time,
                    "open": float(c.open),
                    "high": float(c.high),
                    "low": float(c.low),
                    "close": float(c.close),
                    "volume": float(c.volume),
                }
                for c in historical_window[-self.cnn_lookback :]
            ]
        ).set_index("time")
        overlays = {
            "ict.fvg_low": feature_values.get("ict.fvg_low"),
            "ict.fvg_high": feature_values.get("ict.fvg_high"),
            "time.session_killzone": feature_values.get("time.session_killzone"),
            "time.session": feature_values.get("time.session"),
            "pa.ema_trend_up": feature_values.get("pa.ema_trend_up"),
        }
        should_render = True
        if self.cnn_render_mode == "setups":
            fvg_low = overlays.get("ict.fvg_low")
            fvg_high = overlays.get("ict.fvg_high")
            has_fvg = fvg_low is not None and not pd.isna(fvg_low) and fvg_high is not None and not pd.isna(fvg_high)
            should_render = bool(has_fvg)
        if not should_render:
            return {}

        embedding, tag, image_id, image_path = self.visual_cnn.process_ohlcv_data(
            window_df, overlays=overlays, save_image=self.visual_cnn.save_images
        )
        return {
            "embedding": embedding.tolist(),
            "pattern_tag": tag,
            "image_id": image_id,
            "image_path": image_path,
        }

    def _to_serializable(self, data: Dict[str, Any]) -> Dict[str, Any]:
        serializable: Dict[str, Any] = {}
        for k, v in data.items():
            if isinstance(v, np.bool_):
                serializable[k] = bool(v)
            elif isinstance(v, np.integer):
                serializable[k] = int(v)
            elif isinstance(v, (np.floating, float, int, str, bool)) or v is None:
                serializable[k] = None if (isinstance(v, float) and np.isnan(v)) else v
            elif isinstance(v, np.ndarray):
                serializable[k] = v.tolist()
            else:
                try:
                    serializable[k] = float(v) if isinstance(v, Decimal) else v
                except Exception:
                    serializable[k] = str(v)
        return serializable

    def _default_strategy(self, symbol: str, timeframe: str) -> Strategy:
        return RsiMeanReversionStrategy(symbol=symbol, timeframe=timeframe)

    def _signal_side_to_enum(self, side: str) -> Optional[Side]:
        lowered = side.lower()
        if lowered == "long":
            return Side.LONG
        if lowered == "short":
            return Side.SHORT
        if lowered == "flat":
            return Side.NONE
        return None

    def _position_label(self, trade: Optional[TradeRecord]) -> str:
        if trade is None:
            return "flat"
        if trade.side == Side.LONG:
            return "long"
        if trade.side == Side.SHORT:
            return "short"
        return "flat"

    def _compute_max_drawdown(self, equity_curve: List[tuple[datetime, float]]) -> float:
        peak = None
        max_drawdown = 0.0
        for _, equity in equity_curve:
            if peak is None or equity > peak:
                peak = equity
            if peak and equity < peak:
                drawdown = (peak - equity) / peak * 100.0
                max_drawdown = max(max_drawdown, drawdown)
        return max_drawdown

    def _compute_sharpe_sortino(self, equity_curve: List[tuple[datetime, float]]) -> tuple[float | None, float | None]:
        if len(equity_curve) < 2:
            return None, None
        returns: List[float] = []
        prev_equity = equity_curve[0][1]
        for _, equity in equity_curve[1:]:
            if prev_equity <= 0:
                prev_equity = equity
                continue
            returns.append((equity - prev_equity) / prev_equity)
            prev_equity = equity
        if not returns:
            return None, None
        mean = float(np.mean(returns))
        std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
        sharpe = None if std == 0 else (mean / std) * math.sqrt(len(returns))
        downside = [r for r in returns if r < 0]
        if not downside:
            sortino = float("inf") if mean > 0 else None
        else:
            down_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else abs(downside[0])
            sortino = None if down_std == 0 else (mean / down_std) * math.sqrt(len(returns))
        return sharpe, sortino


__all__ = [
    "TradeRecord",
    "Candle",
    "AlphaMiningResult",
    "Side",
    "OrderStatus",
    "Timeframe",
    "AlphaMinerEngine",
    "ProgrammaticDecoderEngine",
    "VisualCNNEngine",
    "NewsNLPEngine",
    "BacktestEngine",
]
