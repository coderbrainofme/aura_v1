"""
Engine 5: Strategy Zoo Manager

This engine is responsible for storing, organizing, and managing a collection
of micro-strategies derived from alpha mining.
"""
from __future__ import annotations

from typing import List, Dict, Any, Optional
from uuid import UUID
import json

from aura.core.types import MicroStrategy, Side


class StrategyZooManager:
    """
    Manages a collection of MicroStrategies.
    """

    def __init__(self, storage_path: str = "strategy_zoo.json"):
        self.strategies: Dict[UUID, MicroStrategy] = {}
        self.storage_path = storage_path
        self.load() # Load existing strategies on initialization

    def add_strategy(self, strategy: MicroStrategy):
        """
        Adds a new micro-strategy to the zoo.
        """
        if strategy.id in self.strategies:
            print(f"Warning: Strategy with ID {strategy.id} already exists. Overwriting.")
        self.strategies[strategy.id] = strategy
        self.save()

    def get_strategy(self, strategy_id: UUID) -> Optional[MicroStrategy]:
        """
        Retrieves a strategy by its ID.
        """
        return self.strategies.get(strategy_id)

    def get_strategies(
        self,
        labels: Optional[List[str]] = None,
        regimes: Optional[List[str]] = None,
        action: Optional[Side] = None,
    ) -> List[MicroStrategy]:
        """
        Retrieves strategies based on filtering criteria.
        """
        filtered_strategies = []
        for strategy in self.strategies.values():
            match = True
            if labels and not any(label in strategy.labels for label in labels):
                match = False
            if regimes and not any(regime in strategy.regime_applicability for regime in regimes):
                match = False
            if action and strategy.action != action:
                match = False
            
            if match:
                filtered_strategies.append(strategy)
        return filtered_strategies

    def save(self):
        """
        Saves the current state of the strategy zoo to a JSON file.
        """
        with open(self.storage_path, "w") as f:
            # Custom encoder for UUID and Enum
            json.dump(
                {str(k): v.model_dump_json() for k, v in self.strategies.items()},
                f,
                indent=4
            )

    def load(self):
        """
        Loads strategies from a JSON file into the zoo.
        """
        try:
            with open(self.storage_path, "r") as f:
                data = json.load(f)
                self.strategies = {
                    UUID(k): MicroStrategy.model_validate_json(v) for k, v in data.items()
                }
        except FileNotFoundError:
            print(f"No existing strategy zoo found at {self.storage_path}. Starting with an empty zoo.")
        except json.JSONDecodeError:
            print(f"Error decoding JSON from {self.storage_path}. Starting with an empty zoo.")
