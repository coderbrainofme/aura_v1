"""
Engine 11: Portfolio Manager

This engine is responsible for managing the overall trading portfolio,
tracking open positions, and enforcing portfolio-level risk rules.
"""
from __future__ import annotations

from typing import Dict, List
import uuid

from aura.core.types import TradeRecord, OrderStatus


class PortfolioManager:
    """
    Manages open trade records and tracks portfolio state.
    """

    def __init__(self):
        """Initializes the PortfolioManager."""
        self.open_trades: Dict[uuid.UUID, TradeRecord] = {}
        self.closed_trades: List[TradeRecord] = []
        print("PortfolioManager: Initialized.")

    def add_trade(self, trade_record: TradeRecord):
        """
        Adds a new open trade to the portfolio.

        Args:
            trade_record: The TradeRecord to add. Must have status OPEN or NEW.
        """
        if trade_record.status not in [OrderStatus.OPEN, OrderStatus.NEW]:
            raise ValueError("Only OPEN or NEW trades can be added to open_trades.")
        self.open_trades[trade_record.id] = trade_record
        print(f"PortfolioManager: Added trade {trade_record.id} to open trades.")

    def update_trade(self, trade_record: TradeRecord):
        """
        Updates an existing trade record in the portfolio.

        If the trade status changes to CLOSED, CANCELLED, or REJECTED,
        it is moved from open_trades to closed_trades.

        Args:
            trade_record: The updated TradeRecord.
        """
        if trade_record.id not in self.open_trades:
            print(f"PortfolioManager: Warning: Trade {trade_record.id} not found in open trades for update.")
            return

        if trade_record.status in [OrderStatus.CLOSED, OrderStatus.CANCELLED, OrderStatus.REJECTED]:
            self.closed_trades.append(trade_record)
            del self.open_trades[trade_record.id]
            print(f"PortfolioManager: Moved trade {trade_record.id} to closed trades with status {trade_record.status.value}.")
        else:
            self.open_trades[trade_record.id] = trade_record
            print(f"PortfolioManager: Updated trade {trade_record.id} in open trades.")

    def get_open_trades(self) -> List[TradeRecord]:
        """Returns a list of all currently open trade records."""
        return list(self.open_trades.values())

    def get_closed_trades(self) -> List[TradeRecord]:
        """Returns a list of all closed trade records."""
        return self.closed_trades

    def get_total_exposure(self) -> float:
        """
        Calculates the total notional exposure of all open trades.
        (Simplified for now, assumes size is in base units and entry_price is in quote per base)
        """
        total_exposure = 0.0
        for trade in self.open_trades.values():
            # Assuming symbol is XAUUSD, size is in lots, entry_price is USD/oz
            # This needs to be more sophisticated for real-world use
            total_exposure += float(trade.size) * float(trade.entry_price)
        return total_exposure
