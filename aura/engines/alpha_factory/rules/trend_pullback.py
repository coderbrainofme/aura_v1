"""Trend + pullback continuation strategy."""
from __future__ import annotations

import math
from typing import Optional

from aura.core.features import FeatureVector
from aura.core.strategy import SovereignSignal, StrategyContext
from aura.core.types import Candle

from ..base import BaseStrategy
from ..registry import register_strategy


def _to_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan


class TrendPullbackStrategy(BaseStrategy):
    """Trades in the direction of momentum after a discount/premium pullback."""

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        trend_threshold: float = 0.5,
        pullback_zone: float = 0.35,
        name: str | None = None,
    ) -> None:
        default_name = name or f"trend_pullback_{int(trend_threshold * 10)}"
        super().__init__(default_name)
        self.symbol = symbol
        self.timeframe = timeframe
        self.trend_threshold = trend_threshold
        self.pullback_zone = pullback_zone

    def _trend_bias(self, momentum: float) -> Optional[str]:
        if math.isnan(momentum):
            return None
        if momentum >= self.trend_threshold:
            return "long"
        if momentum <= -self.trend_threshold:
            return "short"
        return None

    def on_bar(
        self,
        candle: Candle,
        features: FeatureVector,
        context: StrategyContext,
    ) -> Optional[SovereignSignal]:
        values = features.values
        momentum = _to_float(values.get("pa.momentum_10_period"))
        bias = self._trend_bias(momentum)
        if not bias:
            return None

        close_pos = _to_float(values.get("pa.close_pos_in_range"))
        if math.isnan(close_pos):
            return None

        side: Optional[str] = None
        pullback_score = 0.0
        if bias == "long" and close_pos <= self.pullback_zone:
            side = "long"
            pullback_score = max(0.0, self.pullback_zone - close_pos) / self.pullback_zone
        elif bias == "short" and close_pos >= (1.0 - self.pullback_zone):
            side = "short"
            pullback_score = max(0.0, close_pos - (1.0 - self.pullback_zone)) / self.pullback_zone

        if not side:
            return None

        volatility = _to_float(values.get("pa.realized_volatility"))
        vol_score = 0.0 if math.isnan(volatility) else min(0.5, max(0.0, volatility))
        momentum_score = min(1.0, abs(momentum) / max(0.1, self.trend_threshold))
        confidence = max(0.3, min(1.0, 0.4 * momentum_score + 0.4 * pullback_score + 0.2 * vol_score))
        size_hint = 0.5 + confidence
        reason = f"trend_pullback({side},mom={momentum:.2f},pos={close_pos:.2f})"

        return SovereignSignal(
            id=f"trend-pb-{candle.time.isoformat()}",
            symbol=self.symbol,
            timeframe=self.timeframe,
            timestamp=candle.time,
            side=side,
            confidence=confidence,
            size_hint=size_hint,
            reason=reason,
            meta={
                "strategy_name": self.name,
                "momentum": momentum,
                "pullback_score": pullback_score,
            },
        )


register_strategy("trend_pullback", TrendPullbackStrategy)
