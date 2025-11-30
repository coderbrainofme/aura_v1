"""Utilities for building Brain Advisor training datasets from backtests."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Sequence

import pandas as pd

from aura.core.results import BacktestResult


DEFAULT_FEATURE_KEYS: Sequence[str] = (
    "pa.rsi",
    "pa.atr",
    "pa.candle_size_vs_atr",
    "pa.close_pos_in_range",
    "pa.consecutive_bullish_candles",
    "pa.consecutive_bearish_candles",
    "pa.bullish_engulfing",
    "pa.bearish_engulfing",
    "pa.bullish_pin_bar",
    "pa.bearish_pin_bar",
    "pa.momentum_10_period",
    "ict.displacement_vs_atr",
    "ict.fvg_size",
    "ict.bullish_liquidity_sweep",
    "ict.bearish_liquidity_sweep",
    "wyckoff.accumulation_phase",
    "wyckoff.distribution_phase",
    "wyckoff.sos",
    "wyckoff.sow",
    "time.session",
    "time.minutes_since_session_open",
    "time.minutes_to_session_end",
)


@dataclass
class BrainSample:
    trade_id: str
    timestamp_entry: datetime
    timestamp_exit: datetime | None
    symbol: str
    timeframe: str
    strategy_name: str
    side: str
    holding_minutes: float | None
    pnl: float
    r_multiple: float
    win_flag: int
    signal_confidence: float | None
    signal_reason: str | None
    guardian_state: str | None
    guardian_consecutive_losses: int | None
    guardian_size_multiplier: float | None
    portfolio_equity: float | None
    portfolio_drawdown_pct: float | None
    open_positions: int | None
    max_equity: float | None
    dataset_split: str
    chaos_variant: int | None
    features: Dict[str, Any] = field(default_factory=dict)

    def to_row(self, feature_keys: Sequence[str]) -> Dict[str, Any]:
        row = {
            "trade_id": self.trade_id,
            "timestamp_entry": self.timestamp_entry,
            "timestamp_exit": self.timestamp_exit,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "strategy_name": self.strategy_name,
            "side": self.side,
            "holding_minutes": self.holding_minutes,
            "pnl": self.pnl,
            "r_multiple": self.r_multiple,
            "win_flag": self.win_flag,
            "signal_confidence": self.signal_confidence,
            "signal_reason": self.signal_reason,
            "guardian_state": self.guardian_state,
            "guardian_consecutive_losses": self.guardian_consecutive_losses,
            "guardian_size_multiplier": self.guardian_size_multiplier,
            "portfolio_equity": self.portfolio_equity,
            "portfolio_drawdown_pct": self.portfolio_drawdown_pct,
            "open_positions": self.open_positions,
            "max_equity": self.max_equity,
            "dataset_split": self.dataset_split,
            "chaos_variant": self.chaos_variant,
        }
        for key in feature_keys:
            row[f"feat__{key}"] = self.features.get(key)
        return row


class BrainDatasetBuilder:
    """Build structured samples from BacktestResult objects."""

    def __init__(self, feature_keys: Sequence[str] | None = None) -> None:
        self.feature_keys = list(feature_keys) if feature_keys else list(DEFAULT_FEATURE_KEYS)

    def samples_from_backtest(
        self,
        result: BacktestResult,
        *,
        split_label: str | None = None,
    ) -> List[BrainSample]:
        split = split_label or result.config.phase.value
        samples: List[BrainSample] = []
        timeframe_value = result.config.timeframe
        for trade in result.trades:
            if trade.entry_time is None:
                continue
            context = trade.context or {}
            feature_map = context.get("features", {}) or {}
            strategy_name = context.get("strategy_name") or context.get("signal", {}).get("meta", {}).get("strategy_name")
            strategy_name = strategy_name or "unknown"
            guardian_state = context.get("guardian_state")
            guardian_losses = context.get("guardian_consecutive_losses")
            guardian_size = context.get("guardian_size_multiplier")
            portfolio_snapshot = context.get("portfolio", {}) or {}
            risk_meta = context.get("risk", {}) or {}
            pnl_value = float(trade.pnl or 0.0)
            risk_cash = risk_meta.get("risk_per_trade_cash")
            r_multiple = pnl_value / risk_cash if risk_cash else 0.0
            holding_minutes = None
            if trade.exit_time:
                delta = trade.exit_time - trade.entry_time
                holding_minutes = delta.total_seconds() / 60.0
            sample = BrainSample(
                trade_id=str(trade.signal_id),
                timestamp_entry=trade.entry_time,
                timestamp_exit=trade.exit_time,
                symbol=trade.symbol,
                timeframe=timeframe_value,
                strategy_name=strategy_name,
                side=trade.side.value if hasattr(trade.side, "value") else str(trade.side),
                holding_minutes=holding_minutes,
                pnl=pnl_value,
                r_multiple=r_multiple,
                win_flag=1 if pnl_value > 0 else 0,
                signal_confidence=(context.get("signal", {}) or {}).get("confidence"),
                signal_reason=(context.get("signal", {}) or {}).get("reason"),
                guardian_state=guardian_state,
                guardian_consecutive_losses=guardian_losses,
                guardian_size_multiplier=guardian_size,
                portfolio_equity=portfolio_snapshot.get("equity"),
                portfolio_drawdown_pct=portfolio_snapshot.get("current_drawdown_pct"),
                open_positions=portfolio_snapshot.get("open_positions"),
                max_equity=portfolio_snapshot.get("max_equity"),
                dataset_split=split,
                chaos_variant=result.config.seed,
                features=feature_map,
            )
            samples.append(sample)
        return samples

    def rows_from_results(
        self,
        results: Iterable[BacktestResult],
        *,
        split_label: str | None = None,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for result in results:
            for sample in self.samples_from_backtest(result, split_label=split_label):
                rows.append(sample.to_row(self.feature_keys))
        return rows

    def dataframe_from_rows(self, rows: List[Dict[str, Any]]) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame(columns=[
                "trade_id",
                "timestamp_entry",
                "symbol",
                "strategy_name",
                "win_flag",
            ])
        df = pd.DataFrame(rows)
        df["timestamp_entry"] = pd.to_datetime(df["timestamp_entry"])
        if "timestamp_exit" in df.columns:
            df["timestamp_exit"] = pd.to_datetime(df["timestamp_exit"])
        return df


__all__ = ["BrainSample", "BrainDatasetBuilder", "DEFAULT_FEATURE_KEYS"]
