"""AlphaFactory aggregates multiple strategies."""
from __future__ import annotations

from typing import Callable, List

from aura.core.features import FeatureVector
from aura.core.strategy import SovereignSignal, Strategy, StrategyContext
from aura.core.types import Candle

ContextProvider = Callable[[Strategy], StrategyContext]


class AlphaFactory:
    def __init__(self, strategies: List[Strategy]):
        self.strategies = strategies

    def on_bar(
        self,
        candle: Candle,
        features: FeatureVector,
        context_provider: ContextProvider,
    ) -> List[SovereignSignal]:
        signals: List[SovereignSignal] = []
        for strategy in self.strategies:
            context = context_provider(strategy)
            signal = strategy.on_bar(candle, features, context)
            if signal:
                if signal.meta is None:
                    signal.meta = {}
                signal.meta.setdefault("strategy_name", getattr(strategy, "name", strategy.__class__.__name__))
                signals.append(signal)
        return signals


__all__ = ["AlphaFactory"]
