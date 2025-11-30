"""
Engine 4: The Alpha Mining Engine

This engine is responsible for "Pass 2" of the backtesting process:
Alpha Mining on Losers. It takes the output of a "Pass 1" backtest,
isolates the losing trades, and attempts to find a "fix" for each one.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from aura.core.enums import Side
from aura.core.types import Candle, TradeSnapshot


class AlphaMiningEngine:
    """
    Analyzes losing trades and simulates alternative scenarios to find fixes.
    """

    def __init__(self):
        """Initializes the AlphaMiningEngine."""
        print("AlphaMiningEngine: Initialized.")

    def run_pass_2(
        self,
        pass_1_snapshots: List[TradeSnapshot],
        candles: List[Candle],
    ) -> List[TradeSnapshot]:
        """
        Analyzes losing trades from Pass 1 and generates "fixed" snapshots.

        Args:
            pass_1_snapshots: The list of TradeSnapshot objects from the Pass 1 run.
            candles: The full list of historical Candle objects used in the Pass 1 run.

        Returns:
            A list of new TradeSnapshot objects, one for each successfully "fixed" loser.
        """
        losing_snapshots = [s for s in pass_1_snapshots if s.outcome == -1]
        print(f"AlphaMiningEngine: Found {len(losing_snapshots)} losing trades to analyze.")

        fixed_snapshots: List[TradeSnapshot] = []
        for snapshot in losing_snapshots:
            fixed_snapshot = self._find_best_fix(snapshot, candles)
            if fixed_snapshot:
                fixed_snapshots.append(fixed_snapshot)
        
        print(f"AlphaMiningEngine: Generated {len(fixed_snapshots)} potential fixes.")
        return fixed_snapshots

    def _find_best_fix(
        self,
        losing_snapshot: TradeSnapshot,
        candles: List[Candle],
    ) -> Optional[TradeSnapshot]:
        """
        Simulates different scenarios to find the best fix for a losing trade.
        Compares potential fixes and returns the one with the highest R-multiple.
        """
        best_fix = None
        best_r_multiple = losing_snapshot.r_multiple

        fixer_functions = [
            self._fix_by_flipping_side,
            self._fix_by_skipping_news,
            self._fix_by_tighter_stop,
        ]

        for fixer in fixer_functions:
            potential_fix = fixer(losing_snapshot, candles, best_r_multiple)
            if potential_fix and potential_fix.fixed_r_multiple > best_r_multiple:
                best_r_multiple = potential_fix.fixed_r_multiple
                best_fix = potential_fix
        
        return best_fix

    def _fix_by_flipping_side(self, snapshot: TradeSnapshot, candles: List[Candle], best_r_so_far: float) -> Optional[TradeSnapshot]:
        """Tries to fix a trade by flipping the side."""
        try:
            entry_index = next(i for i, c in enumerate(candles) if c.time == snapshot.timestamp)
        except StopIteration:
            return None

        flipped_side = Side.SHORT if snapshot.side == Side.LONG else Side.LONG
        sim_result = self._resimulate_trade(
            entry_index=entry_index,
            entry_price=snapshot.entry_price,
            stop_loss=snapshot.stop_loss,
            take_profit=snapshot.target_price,
            side=flipped_side,
            candles=candles,
        )

        if sim_result and sim_result["r_multiple"] > best_r_so_far:
            fix = snapshot.model_copy(deep=True)
            fix.pass_id = "pass_2_alpha"
            fix.fix_type = "direction_change"
            fix.fixed_side = flipped_side
            fix.fixed_entry_price = snapshot.entry_price
            fix.fixed_stop_loss = snapshot.stop_loss
            fix.fixed_target_price = snapshot.target_price
            fix.fixed_outcome = sim_result["outcome"]
            fix.fixed_r_multiple = sim_result["r_multiple"]
            return fix
        return None

    def _fix_by_skipping_news(self, snapshot: TradeSnapshot, candles: List[Candle], best_r_so_far: float) -> Optional[TradeSnapshot]:
        """Tries to fix a trade by skipping it if it's near high-impact news."""
        news_minutes_to_next = snapshot.news_features.get("news.minutes_to_next_event")
        news_next_impact = snapshot.news_features.get("news.next_event_impact")
        NEWS_PROXIMITY_THRESHOLD_MINS = 60
        HIGH_IMPACT_NEWS = ["high"]

        if (news_minutes_to_next is not None and 
            0 < news_minutes_to_next <= NEWS_PROXIMITY_THRESHOLD_MINS and
            news_next_impact in HIGH_IMPACT_NEWS):
            
            if 0 > best_r_so_far:
                fix = snapshot.model_copy(deep=True)
                fix.pass_id = "pass_2_alpha"
                fix.fix_type = "skip_news_event"
                fix.fixed_side = None
                fix.fixed_entry_price = None
                fix.fixed_stop_loss = None
                fix.fixed_target_price = None
                fix.fixed_outcome = 0
                fix.fixed_r_multiple = 0.0
                return fix
        return None

    def _fix_by_tighter_stop(self, snapshot: TradeSnapshot, candles: List[Candle], best_r_so_far: float) -> Optional[TradeSnapshot]:
        """Tries to fix a trade by using a tighter stop loss."""
        try:
            entry_index = next(i for i, c in enumerate(candles) if c.time == snapshot.timestamp)
        except StopIteration:
            return None

        original_atr = snapshot.decoder_features.get("pa.atr", 0.0)
        if original_atr == 0.0:
            return None

        # Let's try a 1.0 ATR stop loss
        tighter_stop_multiplier = 1.0
        new_stop_loss = 0.0
        if snapshot.side == Side.LONG:
            new_stop_loss = snapshot.entry_price - (original_atr * tighter_stop_multiplier)
        else: # SHORT
            new_stop_loss = snapshot.entry_price + (original_atr * tighter_stop_multiplier)

        sim_result = self._resimulate_trade(
            entry_index=entry_index,
            entry_price=snapshot.entry_price,
            stop_loss=new_stop_loss,
            take_profit=snapshot.target_price, # Keep original target
            side=snapshot.side,
            candles=candles,
        )

        if sim_result and sim_result["r_multiple"] > best_r_so_far:
            fix = snapshot.model_copy(deep=True)
            fix.pass_id = "pass_2_alpha"
            fix.fix_type = "tighter_stop"
            fix.fixed_side = snapshot.side
            fix.fixed_entry_price = snapshot.entry_price
            fix.fixed_stop_loss = new_stop_loss
            fix.fixed_target_price = snapshot.target_price
            fix.fixed_outcome = sim_result["outcome"]
            fix.fixed_r_multiple = sim_result["r_multiple"]
            return fix
        return None

    def _resimulate_trade(
        self,
        entry_index: int,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        side: Side,
        candles: List[Candle],
    ) -> Optional[Dict[str, Any]]:
        """
        A simple re-simulation of a single trade to find its outcome.
        """
        for i in range(entry_index + 1, len(candles)):
            candle = candles[i]
            exit_reason = None
            exit_price = None

            if side == Side.LONG:
                if float(candle.low) <= stop_loss:
                    exit_reason, exit_price = "stop_loss", stop_loss
                elif float(candle.high) >= take_profit:
                    exit_reason, exit_price = "take_profit", take_profit
            else:  # SHORT
                if float(candle.high) >= stop_loss:
                    exit_reason, exit_price = "stop_loss", stop_loss
                elif float(candle.low) <= take_profit:
                    exit_reason, exit_price = "take_profit", take_profit
            
            if exit_reason:
                outcome = 1 if exit_reason == "take_profit" else -1
                risk_per_unit = abs(entry_price - stop_loss)
                reward_per_unit = abs(exit_price - entry_price)
                r_multiple = (reward_per_unit / risk_per_unit) * outcome if risk_per_unit > 0 else 0
                
                return {
                    "outcome": outcome,
                    "r_multiple": r_multiple,
                    "exit_price": exit_price,
                    "duration_bars": i - entry_index,
                }
        
        return None # Trade did not exit by the end of the dataset
