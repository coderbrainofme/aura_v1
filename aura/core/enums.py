from enum import Enum
from datetime import timedelta


class Timeframe(Enum):
    """
    Standard market timeframes with helper conversion to timedelta.
    """

    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"
    W1 = "1w"

    def to_timedelta(self) -> timedelta:
        mapping = {
            Timeframe.M1: timedelta(minutes=1),
            Timeframe.M5: timedelta(minutes=5),
            Timeframe.M15: timedelta(minutes=15),
            Timeframe.M30: timedelta(minutes=30),
            Timeframe.H1: timedelta(hours=1),
            Timeframe.H4: timedelta(hours=4),
            Timeframe.D1: timedelta(days=1),
            Timeframe.W1: timedelta(weeks=1),
        }
        return mapping[self]

    def __str__(self) -> str:
        return self.value


class Side(Enum):
    """Represents the side of a trade or signal."""

    LONG = "LONG"
    SHORT = "SHORT"
    NONE = "NONE"

    def __str__(self) -> str:
        return self.value


class OrderStatus(Enum):
    """
    Lifecycle status of a trade/order.
    (We use this for positions too: NEW -> OPEN -> CLOSED).
    """

    NEW = "NEW"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"

    def __str__(self) -> str:
        return self.value


class RegimeScope(Enum):
    """Scope of a market regime event from the Janus Engine."""

    GLOBAL = "GLOBAL"
    ASSET_CLASS = "ASSET_CLASS"
    SYMBOL = "SYMBOL"

    def __str__(self) -> str:
        return self.value


class RiskCode(Enum):
    """
    Risk event codes emitted by the Guardian.
    These are machine-readable reasons for risk alerts.
    """

    # Position / capital risks
    OVERSIZED_POSITION = "OVERSIZED_POSITION"
    INSUFFICIENT_MARGIN = "INSUFFICIENT_MARGIN"

    # Behavioral risks
    REVENGE_TRADE_DETECTED = "REVENGE_TRADE_DETECTED"
    OVER_TRADING = "OVER_TRADING"
    CHASING_MARKET = "CHASING_MARKET"

    # Portfolio level risks
    MAX_DRAWDOWN_BREACH = "MAX_DRAWDOWN_BREACH"
    MAX_LOSS_BREACH = "MAX_LOSS_BREACH"
    CORRELATION_RISK = "CORRELATION_RISK"

    # System / user state
    COOLDOWN_TRIGGERED = "COOLDOWN_TRIGGERED"
    SIMULATOR_PROFICIENCY_NOT_MET = "SIMULATOR_PROFICIENCY_NOT_MET"

    def __str__(self) -> str:
        return self.value


class SystemComponent(Enum):
    """Identifies the origin component for a SystemEvent."""

    PROMETHEUS = "PROMETHEUS"
    JANUS = "JANUS"
    ORACLE = "ORACLE"
    GUARDIAN = "GUARDIAN"
    ATLAS = "ATLAS"
    PORTFOLIO_MANAGER = "PORTFOLIO_MANAGER"

    def __str__(self) -> str:
        return self.value


class SystemEventType(Enum):
    """Types of system-level events."""

    STRATEGY_PAUSED = "STRATEGY_PAUSED"
    STRATEGY_RESUMED = "STRATEGY_RESUMED"
    MODEL_DEPLOYED = "MODEL_DEPLOYED"
    REGIME_CHANGE_ALERT = "REGIME_CHANGE_ALERT"
    DATA_PIPELINE_ERROR = "DATA_PIPELINE_ERROR"
    SHUTDOWN_SIGNAL = "SHUTDOWN_SIGNAL"

    def __str__(self) -> str:
        return self.value
