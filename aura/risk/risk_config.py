"""Risk configuration dataclasses and helpers."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskConfig:
    """Static limits for portfolio and execution risk."""

    starting_equity: float
    account_currency: str
    risk_per_trade_pct: float
    max_daily_drawdown_pct: float
    max_weekly_drawdown_pct: float
    max_open_positions: int
    max_symbol_exposure_pct: float
    max_total_exposure_pct: float
    commission_per_trade: float
    slippage_bps: float


def default_gold_risk_config() -> RiskConfig:
    """Conservative defaults tuned for intraday XAUUSD probes."""

    return RiskConfig(
        starting_equity=100_000.0,
        account_currency="USD",
        risk_per_trade_pct=0.3,  # 0.3% of equity
        max_daily_drawdown_pct=5.0,
        max_weekly_drawdown_pct=10.0,
        max_open_positions=2,
        max_symbol_exposure_pct=400.0,
        max_total_exposure_pct=800.0,
        commission_per_trade=3.0,
        slippage_bps=1.5,
    )


__all__ = ["RiskConfig", "default_gold_risk_config"]
