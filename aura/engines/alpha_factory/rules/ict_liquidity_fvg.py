"""ICT liquidity sweep + FVG retest strategy."""
from __future__ import annotations

import math
from typing import Optional

from aura.core.features import FeatureVector
from aura.core.strategy import SovereignSignal, StrategyContext
from aura.core.types import Candle

from ..base import BaseStrategy
from ..registry import register_strategy


def _as_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan


class IctLiquiditySweepStrategy(BaseStrategy):
    """Flags liquidity grabs that leave a clean FVG displacement."""

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        min_displacement_vs_atr: float = 1.5,
        min_fvg_size_ratio: float = 0.25,
        name: str | None = None,
    ) -> None:
        default_name = name or f"ict_liquidity_fvg_{int(min_displacement_vs_atr * 10)}"
        super().__init__(default_name)
        self.symbol = symbol
        self.timeframe = timeframe
        self.min_displacement_vs_atr = min_displacement_vs_atr
        self.min_fvg_size_ratio = min_fvg_size_ratio

    def on_bar(
        self,
        candle: Candle,
        features: FeatureVector,
        context: StrategyContext,
    ) -> Optional[SovereignSignal]:
        values = features.values
        displacement = _as_float(values.get("ict.displacement_vs_atr"))
        fvg_size = _as_float(values.get("ict.fvg_size"))
        atr = _as_float(values.get("pa.atr"))
        atr = atr if atr > 0 and not math.isnan(atr) else 1.0

        bullish_setup = bool(values.get("ict.bullish_liquidity_sweep")) and bool(values.get("ict.fvg_bullish"))
        bearish_setup = bool(values.get("ict.bearish_liquidity_sweep")) and bool(values.get("ict.fvg_bearish"))

        meets_displacement = displacement >= self.min_displacement_vs_atr if not math.isnan(displacement) else False
        meets_size = (fvg_size / atr) >= self.min_fvg_size_ratio if not math.isnan(fvg_size) else False

        if not meets_displacement or not meets_size:
            return None

        if bullish_setup:
            side = "long"
            setup = "bullish"
        elif bearish_setup:
            side = "short"
            setup = "bearish"
        else:
            return None

        displacement_score = max(0.0, displacement / (self.min_displacement_vs_atr * 2.0))
        size_score = max(0.0, (fvg_size / atr) / (self.min_fvg_size_ratio * 2.0))
        confidence = max(0.3, min(1.0, displacement_score + size_score))
        size_hint = 0.5 + confidence
        reason = f"ict_liquidity_fvg({setup},disp={displacement:.2f},fvg={fvg_size:.2f})"

        return SovereignSignal(
            id=f"ict-liq-{candle.time.isoformat()}",
            symbol=self.symbol,
            timeframe=self.timeframe,
            timestamp=candle.time,
            side=side,
            confidence=confidence,
            size_hint=size_hint,
            reason=reason,
            meta={
                "strategy_name": self.name,
                "setup": setup,
                "displacement_vs_atr": displacement,
                "fvg_size": fvg_size,
            },
        )


register_strategy("ict_liquidity_fvg", IctLiquiditySweepStrategy)
