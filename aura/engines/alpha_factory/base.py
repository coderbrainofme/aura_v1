"""Base classes for Alpha Factory strategies."""
from __future__ import annotations

from typing import Optional

from aura.core.features import FeatureVector
from aura.core.strategy import SovereignSignal, Strategy, StrategyContext
from aura.core.types import Candle


class BaseStrategy(Strategy):
    """Thin base class to keep Strategy implementations uniform."""

    def __init__(self, name: str | None = None) -> None:
        self.name = name or self.__class__.__name__.lower()

    def on_bar(
        self,
        candle: Candle,
        features: FeatureVector,
        context: StrategyContext,
    ) -> Optional[SovereignSignal]:
        raise NotImplementedError
