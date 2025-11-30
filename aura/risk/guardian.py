"""
Engine 13: Guardian (Risk Firewall)

This engine is the ultimate risk management layer, enforcing high-level
risk rules and potentially vetoing trades or pausing the system.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from datetime import datetime

from aura.core.types import Candle, RiskEvent
from aura.engines.prometheus import SovereignSignal
from aura.core.enums import RiskCode
from aura.live.portfolio_manager import PortfolioManager


class Guardian:
    """
    Enforces portfolio-level risk rules and generates RiskEvents.
    """

    def __init__(self, portfolio_manager: PortfolioManager, max_open_trades: int = 5):
        """
        Initializes the Guardian.

        Args:
            portfolio_manager: An instance of the PortfolioManager.
            max_open_trades: The maximum number of open trades allowed.
        """
        self.portfolio_manager = portfolio_manager
        self.max_open_trades = max_open_trades
        print("Guardian: Initialized.")

    def evaluate_risk(
        self,
        current_candle: Candle,
        new_signal: Optional[SovereignSignal] = None,
    ) -> List[RiskEvent]:
        """
        Evaluates current portfolio risk and potential new signals against rules.

        Args:
            current_candle: The latest Candle object.
            new_signal: An optional new SovereignSignal to evaluate.

        Returns:
            A list of RiskEvent objects for any detected violations.
        """
        risk_events: List[RiskEvent] = []

        # Rule 1: Maximum number of open trades
        if len(self.portfolio_manager.get_open_trades()) >= self.max_open_trades:
            risk_events.append(
                RiskEvent(
                    user_id="SYSTEM", # Or specific user ID
                    risk_code=RiskCode.OVER_TRADING,
                    context={"current_open_trades": len(self.portfolio_manager.get_open_trades()),
                             "max_open_trades": self.max_open_trades}
                )
            )
            # If a new signal is being evaluated, and we are over max trades, veto it.
            if new_signal:
                risk_events.append(
                    RiskEvent(
                        user_id="SYSTEM",
                        risk_code=RiskCode.COOLDOWN_TRIGGERED, # Using this as a generic veto
                        signal_id=new_signal.signal_id,
                        context={"reason": "Max open trades reached."}
                    )
                )

        # Add more risk rules here (e.g., max daily drawdown, position sizing, etc.)

        return risk_events
