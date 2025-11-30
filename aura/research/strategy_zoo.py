"""
Engine 5: Strategy Zoo Manager

This engine manages the collection of "micro-strategies" that are discovered
and refined by the Alpha Mining Engine (Engine 4).
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from aura.core.enums import Side
from aura.core.types import TradeSnapshot


class MicroStrategyPerformance(BaseModel):
    """Performance metrics for a micro-strategy."""
    win_rate: float = 0.0
    avg_r_multiple: float = 0.0
    trade_count: int = 0


class MicroStrategy(BaseModel):
    """
    A single, concrete, testable strategy derived from alpha mining.
    It's a set of conditions and a suggested action.
    """
    id: UUID = Field(default_factory=uuid4)
    name: str
    description: str
    conditions: Dict[str, Any] = Field(description="e.g., {'decoder.pa.atr': {'>': 2.0}}")
    action: Side # The suggested action (LONG or SHORT)
    performance: MicroStrategyPerformance = Field(default_factory=MicroStrategyPerformance)


class StrategyZooManager:
    """
    Creates, manages, and persists a library of micro-strategies.
    """

    def __init__(self, zoo_filepath: Optional[str] = None):
        """
        Initializes the StrategyZooManager.

        Args:
            zoo_filepath: Path to a file to load the zoo from.
        """
        self.strategy_zoo: Dict[UUID, MicroStrategy] = {}
        self.zoo_filepath = zoo_filepath
        if self.zoo_filepath:
            self.load_zoo(self.zoo_filepath)

    def update_from_alpha_pass(self, fixed_snapshots: List[TradeSnapshot]):
        """
        Creates or updates micro-strategies from the "fixed" trades of a Pass 2 run.
        """
        print(f"StrategyZooManager: Updating zoo from {len(fixed_snapshots)} fixed trades.")
        for snapshot in fixed_snapshots:
            if snapshot.fix_type == "skip_news_event":
                # This fix type results in a "filter" or "guard" rather than an entry strategy.
                # A more advanced implementation would create a "StrategyGuard" object here.
                # For now, we'll skip creating a trade-entry strategy from a "skip" fix.
                continue
            
            if snapshot.fix_type == "direction_change":
                # Create a simple strategy based on the flipped side
                conditions = {
                    # In a real implementation, we would try to find the *key* features
                    # that made this a good trade, not just copy everything.
                    # For now, we'll create a placeholder condition.
                    "placeholder_condition": True
                }
                
                new_strategy = MicroStrategy(
                    name=f"Flipped_{snapshot.strategy_fired}_{snapshot.trade_id.hex[:6]}",
                    description=f"Inverted original {snapshot.strategy_fired} trade.",
                    conditions=conditions,
                    action=snapshot.fixed_side,
                )
                self.strategy_zoo[new_strategy.id] = new_strategy
                print(f"  - Created new micro-strategy: {new_strategy.name}")

    def find_matching_strategies(self, features: Dict[str, Any]) -> List[MicroStrategy]:
        """
        Finds all strategies in the zoo whose conditions are met by the current features.
        
        NOTE: This is a placeholder implementation. A real implementation would
        need a robust condition-matching engine.
        """
        # Placeholder: returns no strategies for now.
        return []

    def save_zoo(self, path: Optional[str] = None):
        """Saves the current strategy zoo to a JSON file."""
        filepath = path or self.zoo_filepath
        if not filepath:
            print("Error: No filepath provided to save the zoo.")
            return

        with open(filepath, 'w') as f:
            # Convert UUID keys to strings for JSON serialization
            zoo_dict = {str(k): v.model_dump(mode='json') for k, v in self.strategy_zoo.items()}
            json.dump(zoo_dict, f, indent=2)
        print(f"Strategy zoo saved to {filepath}")

    def load_zoo(self, path: Optional[str] = None):
        """Loads a strategy zoo from a JSON file."""
        filepath = path or self.zoo_filepath
        if not filepath or not os.path.exists(filepath):
            print(f"Zoo file not found at {filepath}. Starting with an empty zoo.")
            return

        with open(filepath, 'r') as f:
            zoo_dict = json.load(f)
            self.strategy_zoo = {
                UUID(k): MicroStrategy(**v) for k, v in zoo_dict.items()
            }
        print(f"Loaded {len(self.strategy_zoo)} strategies from {filepath}")

    def get_zoo_size(self) -> int:
        """Returns the number of strategies in the zoo."""
        return len(self.strategy_zoo)