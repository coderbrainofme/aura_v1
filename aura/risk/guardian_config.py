"""Guardian configuration and decision types."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class GuardianState(Enum):
    NORMAL = "normal"
    CAUTION = "caution"
    HALT = "halt"


@dataclass
class GuardianConfig:
    max_intraday_drawdown_pct: float
    max_weekly_drawdown_pct: float
    max_strategy_drawdown_pct: float
    max_consecutive_losses: int
    cooling_off_minutes: int
    max_error_rate: float
    min_data_quality_score: float
    per_strategy_cooling_minutes: Optional[int] = None


@dataclass
class GuardianDecision:
    state: GuardianState
    size_multiplier: float
    allow_entry: bool
    reason: str


def default_guardian_config() -> GuardianConfig:
    return GuardianConfig(
        max_intraday_drawdown_pct=3.0,
        max_weekly_drawdown_pct=8.0,
        max_strategy_drawdown_pct=10.0,
        max_consecutive_losses=6,
        cooling_off_minutes=120,
        max_error_rate=0.05,
        min_data_quality_score=0.9,
        per_strategy_cooling_minutes=120,
    )


__all__ = [
    "GuardianConfig",
    "GuardianDecision",
    "GuardianState",
    "default_guardian_config",
]
