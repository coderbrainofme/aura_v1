"""Registry for building strategy instances by name."""
from __future__ import annotations

from typing import Callable, Dict

from aura.core.strategy import Strategy

StrategyBuilder = Callable[..., Strategy]

_REGISTRY: Dict[str, StrategyBuilder] = {}


def register_strategy(name: str, builder: StrategyBuilder) -> None:
    key = name.lower()
    _REGISTRY[key] = builder


def create_strategy(name: str, **params) -> Strategy:
    key = name.lower()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown strategy '{name}'")
    return _REGISTRY[key](**params)


def available_strategies() -> Dict[str, StrategyBuilder]:
    return dict(_REGISTRY)


__all__ = ["register_strategy", "create_strategy", "available_strategies"]
