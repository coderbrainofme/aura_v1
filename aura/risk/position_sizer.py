"""Position sizing utilities."""
from __future__ import annotations

from aura.risk.risk_config import RiskConfig


def atr_position_size(
    equity: float,
    risk_config: RiskConfig,
    atr: float,
    pip_value: float,
) -> float:
    """
    Size positions so that a full ATR adverse move risks `risk_per_trade_pct` of equity.
    """

    if atr is None or atr <= 0 or pip_value <= 0:
        return 0.0

    risk_amount = equity * (risk_config.risk_per_trade_pct / 100.0)
    if risk_amount <= 0:
        return 0.0

    size = risk_amount / (atr * pip_value)
    return max(size, 0.0)


__all__ = ["atr_position_size"]
