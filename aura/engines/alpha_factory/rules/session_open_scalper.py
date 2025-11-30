"""Session-focused micro scalper."""
from __future__ import annotations

import math
from typing import Literal, Optional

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


class SessionOpenScalperStrategy(BaseStrategy):
    """Wrangles volatility around major session opens."""

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        session: Literal["ASIA", "LONDON", "NEW_YORK"] = "LONDON",
        entry_window_minutes: int = 45,
        volatility_threshold: float = 0.8,
        mode: Literal["mean_reversion", "breakout"] = "mean_reversion",
        rsi_band: float = 10.0,
        name: str | None = None,
    ) -> None:
        default_name = name or f"session_scalper_{session.lower()}"
        super().__init__(default_name)
        self.symbol = symbol
        self.timeframe = timeframe
        self.session = session.upper()
        self.entry_window_minutes = entry_window_minutes
        self.volatility_threshold = volatility_threshold
        self.mode = mode
        self.rsi_band = rsi_band

    def on_bar(
        self,
        candle: Candle,
        features: FeatureVector,
        context: StrategyContext,
    ) -> Optional[SovereignSignal]:
        values = features.values
        session_label = str(values.get("time.session") or "").upper()
        if session_label != self.session:
            return None

        minutes_since = _to_float(values.get("time.minutes_since_session_open"))
        if math.isnan(minutes_since):
            return None
        if minutes_since < 0 or minutes_since > self.entry_window_minutes:
            return None

        vol_ratio = _to_float(values.get("pa.candle_size_vs_atr"))
        if math.isnan(vol_ratio) or vol_ratio < self.volatility_threshold:
            return None

        side: Optional[str] = None
        reason: Optional[str] = None
        rsi = _to_float(values.get("pa.rsi"))

        if self.mode == "mean_reversion":
            if not math.isnan(rsi):
                if rsi < 50 - self.rsi_band:
                    side = "long"
                    reason = "session_mean_reversion_long"
                elif rsi > 50 + self.rsi_band:
                    side = "short"
                    reason = "session_mean_reversion_short"
            if not side:
                return None
        else:
            if values.get("pa.bullish_engulfing"):
                side = "long"
                reason = "session_breakout_bullish"
            elif values.get("pa.bearish_engulfing"):
                side = "short"
                reason = "session_breakout_bearish"
            else:
                return None

        confidence = max(0.3, min(1.0, vol_ratio / (self.volatility_threshold * 2.0)))
        if not math.isnan(rsi):
            confidence = min(1.0, confidence + abs(rsi - 50.0) / 200.0)
        size_hint = 0.5 + confidence * 0.8
        reason = reason or "session_scalper"

        return SovereignSignal(
            id=f"session-{self.session.lower()}-{candle.time.isoformat()}",
            symbol=self.symbol,
            timeframe=self.timeframe,
            timestamp=candle.time,
            side=side,
            confidence=confidence,
            size_hint=size_hint,
            reason=reason,
            meta={
                "strategy_name": self.name,
                "session": self.session,
                "volatility_ratio": vol_ratio,
                "minutes_since_open": minutes_since,
            },
        )


register_strategy("session_open_scalper", SessionOpenScalperStrategy)
