"""Simple portfolio and position management for backtests."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Optional

from aura.risk.risk_config import RiskConfig


@dataclass
class Position:
    """Represents a single open position."""

    symbol: str
    side: Literal["long", "short"]
    size: float
    entry_price: float
    stop_price: Optional[float] = None
    take_profit_price: Optional[float] = None


@dataclass
class Portfolio:
    """Tracks open positions, cash, equity, and realized PnL."""

    cash: float
    equity: float
    open_positions: Dict[str, Position] = field(default_factory=dict)
    closed_pnl: float = 0.0
    max_equity: float = 0.0

    _last_denial_reason: Optional[str] = field(default=None, init=False)

    def can_open(self, symbol: str, notional: float, risk_config: RiskConfig) -> bool:
        """Return True if opening a trade respects configured exposure limits."""

        self._last_denial_reason = None

        if risk_config.max_open_positions <= 0:
            self._last_denial_reason = "max_open_positions set to 0"
            return False

        if len(self.open_positions) >= risk_config.max_open_positions:
            self._last_denial_reason = "max_open_positions limit reached"
            return False

        equity_ref = max(self.equity, risk_config.starting_equity, 1.0)
        symbol_exposure = self._symbol_exposure(symbol) + abs(notional)
        symbol_limit = equity_ref * (risk_config.max_symbol_exposure_pct / 100.0)

        if symbol_exposure > symbol_limit:
            self._last_denial_reason = (
                f"symbol_exposure {symbol_exposure:.2f} exceeds limit {symbol_limit:.2f}"
            )
            return False

        total_exposure = self._total_exposure() + abs(notional)
        total_limit = equity_ref * (risk_config.max_total_exposure_pct / 100.0)

        if total_exposure > total_limit:
            self._last_denial_reason = (
                f"total_exposure {total_exposure:.2f} exceeds limit {total_limit:.2f}"
            )
            return False

        return True

    def open_position(
        self,
        symbol: str,
        side: Literal["long", "short"],
        size: float,
        entry_price: float,
        *,
        stop_price: Optional[float] = None,
        take_profit_price: Optional[float] = None,
    ) -> Position:
        """Register a new open position."""

        position = Position(
            symbol=symbol,
            side=side,
            size=size,
            entry_price=entry_price,
            stop_price=stop_price,
            take_profit_price=take_profit_price,
        )
        self.open_positions[symbol] = position
        return position

    def close_position(self, symbol: str, price: float, risk_config: RiskConfig) -> float:
        """Close an open position, applying fees and slippage."""

        position = self.open_positions.pop(symbol, None)
        if position is None:
            return 0.0

        if position.side == "long":
            pnl = (price - position.entry_price) * position.size
        else:
            pnl = (position.entry_price - price) * position.size

        slip_perc = risk_config.slippage_bps / 10_000.0
        slippage_cost = (abs(position.entry_price) + abs(price)) * position.size * slip_perc
        total_cost = risk_config.commission_per_trade + slippage_cost
        realized = pnl - total_cost

        self.cash += realized
        self.closed_pnl += realized

        # Equity will be recomputed via mark_to_market downstream
        return realized

    def mark_to_market(self, symbol_to_price: Dict[str, float]) -> None:
        """Update portfolio equity using latest prices."""

        unrealized = 0.0
        for symbol, position in self.open_positions.items():
            price = symbol_to_price.get(symbol, position.entry_price)
            if position.side == "long":
                unrealized += (price - position.entry_price) * position.size
            else:
                unrealized += (position.entry_price - price) * position.size

        self.equity = self.cash + unrealized
        if self.equity > self.max_equity:
            self.max_equity = self.equity

    def current_drawdown_pct(self) -> float:
        """Return current drawdown as a percentage of the equity peak."""

        if self.max_equity <= 0:
            return 0.0
        if self.equity >= self.max_equity:
            return 0.0
        return ((self.max_equity - self.equity) / self.max_equity) * 100.0

    def _symbol_exposure(self, symbol: str) -> float:
        position = self.open_positions.get(symbol)
        if not position:
            return 0.0
        return abs(position.size * position.entry_price)

    def _total_exposure(self) -> float:
        return sum(abs(pos.size * pos.entry_price) for pos in self.open_positions.values())

    def last_denial_reason(self) -> Optional[str]:
        return self._last_denial_reason

