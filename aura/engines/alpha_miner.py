"""
Engine 4: Alpha Mining Engine

This engine is the core of the "loser surgery" process. It takes a losing
trade as input, explores a "search space" of possible modifications (fixes),
and returns a set of "fixed" trade scenarios that could have avoided the loss
or turned it into a win.
"""
from __future__ import annotations

from typing import List, Dict, Any

from aura.core.types import TradeRecord, AlphaMiningResult, Side
from aura.core.enums import OrderStatus


class AlphaMinerEngine:
    """
    Analyzes a losing trade and suggests potential "fixes".
    """

    def run(
        self, losing_trade: TradeRecord, context: Dict[str, Any]
    ) -> List[AlphaMiningResult]:
        """
        Analyzes a losing trade and returns a list of potential fixes.
        
        Scenarios explored:
        1. Flip direction (simple)
        2. Tight SL/TP (0.8x ATR SL, 1.2x SL TP)
        3. RSI Bias Flip (Flip if RSI extreme)
        4. BBP Fade (Flip if BBP extreme)
        5. Dual FVG Skip (Skip if both bullish and bearish FVGs present)
        """
        results: List[AlphaMiningResult] = []
        
        # 1. Simple Flip
        results.extend(self._scenario_flip_direction(losing_trade, context))

        # 2. Tight SL/TP
        results.extend(self._scenario_tight_sl_tp(losing_trade, context))

        # 3. RSI Bias Flip
        results.extend(self._scenario_rsi_flip(losing_trade, context))
        
        # 4. BBP Fade
        results.extend(self._scenario_bbp_fade(losing_trade, context))
        
        # 5. Dual FVG Skip
        results.extend(self._scenario_dual_fvg_skip(losing_trade, context))

        return results

    def _scenario_flip_direction(
        self, trade: TradeRecord, context: Dict[str, Any]
    ) -> List[AlphaMiningResult]:
        flipped_side = Side.SHORT if trade.side == Side.LONG else Side.LONG
        # Simple PnL reversal assumption for v1
        if trade.exit_price is None:
            return []
            
        pnl = (float(trade.exit_price) - float(trade.entry_price)) * (1 if flipped_side == Side.LONG else -1)
        
        fixed_trade = trade.model_copy(
            update={
                "side": flipped_side,
                "pnl": pnl,
                "status": OrderStatus.CLOSED,
            }
        )
        
        return [
            AlphaMiningResult(
                original_trade_id=trade.id,
                fix_description="Flipped trade direction",
                fixed_trade=fixed_trade,
                fixed_outcome=1 if pnl > 0 else -1,
                fixed_r_multiple=1.0 if pnl > 0 else -1.0, # Placeholder R
            )
        ]

    def _scenario_tight_sl_tp(self, trade: TradeRecord, context: Dict[str, Any]) -> List[AlphaMiningResult]:
        """Tighten SL to 0.8*ATR and TP to 1.2*SL_Dist."""
        atr = context.get("features", {}).get("pa.atr")
        if not atr:
            return []
            
        # In a real engine, we would re-simulate the price path here.
        # For now, we mark this as a "candidate" for Pass 3 to verify.
        # We return a placeholder result indicating the parameters.
        
        return [
            AlphaMiningResult(
                original_trade_id=trade.id,
                fix_description="Tight SL/TP (0.8 ATR)",
                fixed_trade=trade, # No change to trade object yet, needs re-sim
                fixed_outcome=0, # Unknown until re-sim
                fixed_r_multiple=0.0,
            )
        ]

    def _scenario_rsi_flip(self, trade: TradeRecord, context: Dict[str, Any]) -> List[AlphaMiningResult]:
        rsi = context.get("features", {}).get("pa.rsi")
        if rsi is None:
            return []
        
        if (rsi > 70 and trade.side == Side.LONG) or (rsi < 30 and trade.side == Side.SHORT):
             return self._scenario_flip_direction(trade, context) # Reuse flip logic
        
        return []

    def _scenario_bbp_fade(self, trade: TradeRecord, context: Dict[str, Any]) -> List[AlphaMiningResult]:
        # Assuming 'pa.bollinger_p' or similar exists, using placeholder if not
        bbp = context.get("features", {}).get("pa.bbp")
        if bbp is None:
            return []
            
        if (bbp > 1.0 and trade.side == Side.LONG) or (bbp < 0.0 and trade.side == Side.SHORT):
            return self._scenario_flip_direction(trade, context)
            
        return []

    def _scenario_dual_fvg_skip(self, trade: TradeRecord, context: Dict[str, Any]) -> List[AlphaMiningResult]:
        fvals = context.get("features", {})
        bull_fvg = fvals.get("ict.fvg_bullish") or fvals.get("ict.bullish_fvg_mitigated")
        bear_fvg = fvals.get("ict.fvg_bearish") or fvals.get("ict.bearish_fvg_mitigated")
        
        if bull_fvg and bear_fvg:
             fixed_trade = trade.model_copy(
                update={
                    "pnl": 0,
                    "status": OrderStatus.CANCELLED,
                }
            )
             return [
                AlphaMiningResult(
                    original_trade_id=trade.id,
                    fix_description="Skipped due to Dual FVG (Choppiness)",
                    fixed_trade=fixed_trade,
                    fixed_outcome=0, # Breakeven / Skipped
                    fixed_r_multiple=0.0,
                )
            ]
        return []

    def _scenario_rsi_filter(
        self, trade: TradeRecord, context: Dict[str, Any]
    ) -> List[AlphaMiningResult]:
        """
        Creates a scenario where the trade is filtered based on RSI.
        """
        rsi = context.get("features", {}).get("pa.rsi")
        if rsi is None:
            return []

        # Example filter: only go long if RSI > 50, only go short if RSI < 50
        if (trade.side == Side.LONG and rsi < 50) or \
           (trade.side == Side.SHORT and rsi > 50):
            
            # If the filter would have prevented the trade, the outcome is a "skip"
            # which we can represent as a breakeven trade with zero pnl
            fixed_trade = trade.model_copy(
                update={
                    "pnl": 0,
                    "status": OrderStatus.CANCELLED, # Or a new "SKIPPED" status
                }
            )
            
            return [
                AlphaMiningResult(
                    original_trade_id=trade.id,
                    fix_description="Skipped trade due to RSI filter",
                    fixed_trade=fixed_trade,
                    fixed_outcome=0, # Breakeven
                    fixed_r_multiple=0,
                )
            ]
        
        return []
