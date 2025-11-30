"""
Base Strategies for the Backtest Engine

This module contains simple, reusable trading strategies that can be plugged
into the BacktestEngine for Pass 1 dataset generation.
"""
from typing import Dict, Any, Optional

from aura.core.enums import Side


def fvg_strategy(features: Dict[str, Any]) -> Optional[Side]:
    """
    A simple strategy that enters based on the presence of a Fair Value Gap (FVG).

    Args:
        features: A dictionary of features for the current candle from the MasterDecoder.

    Returns:
        The trading side (LONG or SHORT) if an entry condition is met, otherwise None.
    """
    is_bullish_entry = features.get("ict.fvg_up_count", 0) > 0
    is_bearish_entry = features.get("ict.fvg_down_count", 0) > 0

    if is_bullish_entry:
        return Side.LONG
    elif is_bearish_entry:
        return Side.SHORT
    
    return None
