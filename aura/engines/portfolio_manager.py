"""
Engine 11: Portfolio Manager

This engine is responsible for managing the overall trading portfolio.
It tracks open positions, calculates real-time PnL, manages portfolio-level
risk, and provides a consolidated view of trading performance.

For the initial implementation, this engine will operate in a DUMMY mode,
simulating portfolio management.
"""
from __future__ import annotations

from typing import Any, Dict, List
from decimal import Decimal
import random

from aura.core.types import TradeRecord, Side


class PortfolioManager:
    """
    Manages a dummy trading portfolio.
    In DUMMY mode, it tracks placeholder positions and provides basic metrics.
    """

    def __init__(self):
        """
        Initializes the PortfolioManager.
        """
        self.open_positions: Dict[str, List[TradeRecord]] = {} # symbol -> list of open trades
        self.closed_trades: List[TradeRecord] = []
        print("PortfolioManager initialized in DUMMY mode.")

    def update_position(self, trade: TradeRecord):
        """
        Updates the portfolio with a new or updated trade.
        """
        if trade.status == "FILLED": # Assuming "FILLED" means open position
            if trade.symbol not in self.open_positions:
                self.open_positions[trade.symbol] = []
            self.open_positions[trade.symbol].append(trade)
            print(f"PortfolioManager: Added dummy open position for {trade.symbol} (Trade ID: {trade.id})")
        elif trade.status == "CLOSED":
            # Remove from open positions if it was there
            if trade.symbol in self.open_positions:
                self.open_positions[trade.symbol] = [
                    pos for pos in self.open_positions[trade.symbol] if pos.id != trade.id
                ]
                if not self.open_positions[trade.symbol]:
                    del self.open_positions[trade.symbol]
            self.closed_trades.append(trade)
            print(f"PortfolioManager: Closed dummy position for {trade.symbol} (Trade ID: {trade.id})")
        else:
            print(f"PortfolioManager: Received trade with status {trade.status}, not handled in dummy mode.")

    def get_portfolio_status(self) -> Dict[str, Any]:
        """
        Returns dummy portfolio status metrics.
        """
        total_pnl = sum(trade.pnl for trade in self.closed_trades if trade.pnl is not None)
        num_open_positions = sum(len(pos_list) for pos_list in self.open_positions.values())
        
        print("PortfolioManager: Providing dummy portfolio status.")
        return {
            "total_pnl": float(total_pnl),
            "num_open_positions": num_open_positions,
            "equity": float(100000 + total_pnl + random.uniform(-500, 500)), # Dummy equity
            "drawdown": random.uniform(0.0, 0.05), # Dummy drawdown
        }
