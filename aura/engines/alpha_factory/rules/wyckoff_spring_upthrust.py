"""Wyckoff spring/upthrust pattern strategy."""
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


class WyckoffSpringUpthrustStrategy(BaseStrategy):
    """Plays Wyckoff springs/upthrusts with SOS/SOW confirmation."""

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        confidence_floor: float = 0.35,
        name: str | None = None,
    ) -> None:
        default_name = name or "wyckoff_spring_upthrust"
        super().__init__(default_name)
        self.symbol = symbol
        self.timeframe = timeframe
        self.confidence_floor = confidence_floor

    def _detect_spring(self, values: dict[str, object]) -> bool:
        base_flag = bool(values.get("wyckoff.spring"))
        accumulation = bool(values.get("wyckoff.accumulation_phase"))
        low_vol_test = bool(values.get("wyckoff.low_vol_test"))
        bullish_pin = bool(values.get("pa.bullish_pin_bar"))
        return base_flag or (accumulation and low_vol_test and bullish_pin)

    def _detect_upthrust(self, values: dict[str, object]) -> bool:
        base_flag = bool(values.get("wyckoff.upthrust"))
        distribution = bool(values.get("wyckoff.distribution_phase"))
        low_vol_test = bool(values.get("wyckoff.low_vol_test"))
        bearish_pin = bool(values.get("pa.bearish_pin_bar"))
        return base_flag or (distribution and low_vol_test and bearish_pin)

    def _strength_score(self, values: dict[str, object]) -> float:
        score = 0.0
        if values.get("wyckoff.sos"):
            score += 0.3
        if values.get("wyckoff.sow"):
            score += 0.3
        if values.get("wyckoff.high_vol_up_bar") or values.get("wyckoff.high_vol_down_bar"):
            score += 0.2
        if values.get("pa.volume_change"):
            vol_delta = _to_float(values.get("pa.volume_change"))
            if not math.isnan(vol_delta):
                score += max(0.0, min(0.2, abs(vol_delta)))
        return score

    def on_bar(
        self,
        candle: Candle,
        features: FeatureVector,
        context: StrategyContext,
    ) -> Optional[SovereignSignal]:
        values = features.values
        spring = self._detect_spring(values)
        upthrust = self._detect_upthrust(values)
        if not spring and not upthrust:
            return None

        reason = None
        side = None
        if spring and not upthrust:
            side = "long"
            reason = "wyckoff_spring"
        elif upthrust and not spring:
            side = "short"
            reason = "wyckoff_upthrust"
        else:
            # conflicting signals, pick trend bias
            momentum = _to_float(values.get("pa.momentum_10_period"))
            if not math.isnan(momentum) and momentum >= 0:
                side = "long"
                reason = "wyckoff_spring_bias"
            else:
                side = "short"
                reason = "wyckoff_upthrust_bias"

        strength = self._strength_score(values)
        confidence = max(self.confidence_floor, min(1.0, self.confidence_floor + strength))
        size_hint = 0.5 + confidence * 0.75

        return SovereignSignal(
            id=f"wyckoff-{candle.time.isoformat()}",
            symbol=self.symbol,
            timeframe=self.timeframe,
            timestamp=candle.time,
            side=side or "flat",
            confidence=confidence,
            size_hint=size_hint,
            reason=reason,
            meta={
                "strategy_name": self.name,
                "spring": spring,
                "upthrust": upthrust,
                "strength": strength,
            },
        )


register_strategy("wyckoff_spring_upthrust", WyckoffSpringUpthrustStrategy)
