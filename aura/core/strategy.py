"""Core strategy dataclasses and protocol definitions."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Optional, Protocol


@dataclass
class SovereignSignal:
    """Represents a strategy's intent for a single bar."""

    id: str
    symbol: str
    timeframe: str
    timestamp: datetime
    side: Literal["long", "short", "flat"]
    confidence: float
    size_hint: float
    reason: Optional[str] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyContext:
    """Lightweight snapshot of current position/account state."""

    symbol: str
    timeframe: str
    position_side: Literal["long", "short", "flat"]
    position_size: float
    equity: float
    extra: dict[str, Any] = field(default_factory=dict)


class Strategy(Protocol):
    """Interface all alpha strategies must implement."""

    def on_bar(
        self,
        candle: "Candle",
        features: "FeatureVector",
        context: StrategyContext,
    ) -> Optional[SovereignSignal]:
        """Return a SovereignSignal for the provided bar, or None."""
        ...

