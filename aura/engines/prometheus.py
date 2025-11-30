"""
Engine 9: Prometheus (The Signal Architect)

This engine acts as the final architect of a trading signal. It takes the
probabilistic advice from the Brain Advisor (Engine 8) and the rich context
from the Strategy Zoo and other engines to construct a complete, human-readable,
and machine-executable "Sovereign Signal" card.
"""
from __future__ import annotations

from typing import Any, Dict, Optional
import uuid
from datetime import datetime, timezone
import numpy as np

from aura.core.enums import Side, Timeframe
from aura.engines.brain_advisor import BrainAdvisor
from aura.research.strategy_zoo import StrategyZooManager


class SovereignSignal:
    """
    Represents a complete, actionable trading signal.
    """
    def __init__(
        self,
        signal_id: str,
        timestamp: datetime,
        symbol: str,
        timeframe: Timeframe,
        side: Side,
        confidence: float,
        narrative: str,
        setup_type: str,
        entry_plan: Dict[str, Any],
        invalidation_conditions: str,
        visual_context_id: Optional[str] = None,
    ):
        self.signal_id = signal_id
        self.timestamp = timestamp
        self.symbol = symbol
        self.timeframe = timeframe
        self.side = side
        self.confidence = confidence
        self.narrative = narrative
        self.setup_type = setup_type
        self.entry_plan = entry_plan
        self.invalidation_conditions = invalidation_conditions
        self.visual_context_id = visual_context_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "timeframe": self.timeframe.value,
            "side": self.side.value,
            "confidence": self.confidence,
            "narrative": self.narrative,
            "setup_type": self.setup_type,
            "entry_plan": self.entry_plan,
            "invalidation_conditions": self.invalidation_conditions,
            "visual_context_id": self.visual_context_id,
        }


class Prometheus:
    """
    Architects trading signals based on Brain Advisor advice and Strategy Zoo.
    """

    def __init__(
        self,
        symbol: str,
        timeframe: Timeframe,
        strategy_zoo_manager: StrategyZooManager,
    ):
        """
        Initializes Prometheus.

        Args:
            symbol: The trading symbol.
            timeframe: The timeframe.
            strategy_zoo_manager: An instance of the StrategyZooManager.
        """
        self.symbol = symbol
        self.timeframe = timeframe
        self.strategy_zoo_manager = strategy_zoo_manager

        # Instantiate the dummy BrainAdvisor
        self.brain_advisor = BrainAdvisor()


    def architect_signal(
        self,
        timestamp: datetime,
        symbol: str,
        timeframe: Timeframe,
        raw_features: Dict[str, Any], # Now takes raw_features
        cnn_embedding: np.ndarray,
    ) -> Optional[SovereignSignal]:
        """
        Architects a trading signal based on current market context.

        Args:
            timestamp: The current market timestamp.
            symbol: The trading symbol.
            timeframe: The current timeframe.
            raw_features: The current raw features (from MasterDecoder and NewsNLPEngine).
            cnn_embedding: The current CNN embedding.

        Returns:
            An Optional SovereignSignal object if a signal is generated, else None.
        """
        advice = self.brain_advisor.advise(raw_features, cnn_embedding)
        p_win = advice.get("p_win", 0.5)
        action = advice.get("action", "HOLD")

        if action == "HOLD":
            return None

        side = Side.LONG if action == "BUY" else Side.SHORT

        # For this initial version, we'll create a generic signal.
        # A more advanced version would consult the StrategyZooManager
        # to find matching micro-strategies and use their specific plans.
        narrative = f"Brain Advisor recommends {action} with p_win={p_win:.2f}."
        setup_type = "BrainAdvisor_Generic"
        entry_plan = {"type": "market_entry", "details": "Enter at current price."}
        invalidation_conditions = "If market moves against prediction significantly."

        signal = SovereignSignal(
            signal_id=str(uuid.uuid4()),
            timestamp=timestamp,
            symbol=symbol,
            timeframe=timeframe,
            side=side,
            confidence=p_win,
            narrative=narrative,
            setup_type=setup_type,
            entry_plan=entry_plan,
            invalidation_conditions=invalidation_conditions,
            visual_context_id=None, # Placeholder for actual image ID
        )
        return signal
