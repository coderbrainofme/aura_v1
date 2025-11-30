"""Simple RSI mean-reversion strategy for GOLD prototyping."""
from __future__ import annotations

import math
from typing import Optional

from aura.core.features import FeatureVector
from aura.core.strategy import SovereignSignal, StrategyContext
from aura.core.types import Candle

from ..base import BaseStrategy
from ..registry import register_strategy


class RsiMeanReversionStrategy(BaseStrategy):
    """RSI-based probe strategy used for dataset creation."""

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        rsi_period: int = 14,
        rsi_oversold: float = 30.0,
        rsi_overbought: float = 70.0,
        min_rr: float = 1.5,
        max_hold_bars: int = 200,
        session_filter: str = "all",
        name: str | None = None,
    ) -> None:
        default_name = name or f"rsi_mean_reversion_{int(rsi_oversold)}_{int(rsi_overbought)}"
        super().__init__(default_name)
        self.symbol = symbol
        self.timeframe = timeframe
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.min_rr = min_rr
        self.max_hold_bars = max_hold_bars
        self.session_filter = session_filter

    def on_bar(
        self,
        candle: Candle,
        features: FeatureVector,
        context: StrategyContext,
    ) -> Optional[SovereignSignal]:
        rsi_value = features.values.get("pa.rsi")
        if rsi_value is None:
            return None

        try:
            rsi = float(rsi_value)
        except (TypeError, ValueError):
            return None

        if math.isnan(rsi):
            return None

        if rsi < self.rsi_oversold:
            side = "long"
        elif rsi > self.rsi_overbought:
            side = "short"
        else:
            return None

        confidence = min(1.0, abs(rsi - 50.0) / 50.0)
        reason = f"rsi_mean_reversion(rsi={rsi:.2f})"

        return SovereignSignal(
            id=f"rsi-{candle.time.isoformat()}",
            symbol=self.symbol,
            timeframe=self.timeframe,
            timestamp=candle.time,
            side=side,
            confidence=confidence,
            size_hint=1.0,
            reason=reason,
            meta={"rsi": rsi, "strategy_name": self.name},
        )


register_strategy("rsi_mean_reversion", RsiMeanReversionStrategy)
