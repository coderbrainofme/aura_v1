"""
This script demonstrates the usage of the AlphaMinerEngine.

It loads a trade log, filters for losing trades, and then runs the
AlphaMinerEngine on each losing trade to find potential "fixes".
"""
import pandas as pd
from decimal import Decimal
from uuid import uuid4
from datetime import datetime

from aura.core.types import TradeRecord, Side
from aura.core.enums import OrderStatus, Timeframe
from aura.engines.alpha_miner import AlphaMinerEngine


def run():
    """
    Loads a trade log, runs the AlphaMinerEngine on losing trades,
    and prints the results.
    """
    # Load the trade log
    try:
        trade_log_df = pd.read_csv("logs/brain_gate_15m_trade_log.csv")
    except FileNotFoundError:
        print("Trade log not found. Please run a simulation first.")
        return

    # Filter for losing trades
    # Calculate PnL
    trade_log_df["pnl"] = trade_log_df.apply(
        lambda row: (row["exit_price"] - row["entry_price"])
        if row["side"] == "LONG"
        else (row["entry_price"] - row["exit_price"]),
        axis=1,
    )
    losing_trades_df = trade_log_df[trade_log_df["pnl"] < 0]

    if losing_trades_df.empty:
        print("No losing trades found in the log.")
        return

    # Instantiate the AlphaMinerEngine
    alpha_miner = AlphaMinerEngine()

    # Analyze each losing trade
    for _, row in losing_trades_df.iterrows():
        # Create a TradeRecord object from the row
        # Note: This is a simplified conversion. A real implementation
        # would need to handle all the fields of the TradeRecord model.
        trade = TradeRecord(
            id=uuid4(),
            signal_id=uuid4(),
            symbol="XAUUSD", # Assuming XAUUSD for this log
            side=Side(row["side"]),
            status=OrderStatus.CLOSED,
            size=1.0, # Dummy size
            entry_price=Decimal(str(row["entry_price"])),
            exit_price=Decimal(str(row["exit_price"])),
            pnl=Decimal(str(row["pnl"])),
            bar_time=datetime.fromisoformat(row["entry_timestamp"]),
            entry_time=datetime.fromisoformat(row["entry_timestamp"]),
            exit_time=datetime.fromisoformat(row["exit_timestamp"]),
            timeframe=Timeframe.M15, # Assuming M15 for this log
            source="SIMULATOR",
        )

        # Create a dummy context
        # A real implementation would load the actual context at the time of the trade
        context = {
            "features": {
                "pa.rsi": 55 # Dummy value
            }
        }

        # Run the AlphaMinerEngine
        results = alpha_miner.run(trade, context)

        # Print the results
        print(f"--- Analysis for trade {trade.id} ---")
        print(f"Original PnL: {trade.pnl}")
        for result in results:
            print(f"  - Fix: {result.fix_description}")
            print(f"    - New PnL: {result.fixed_trade.pnl}")
            print(f"    - New Status: {result.fixed_trade.status}")
        print("-" * 30)


if __name__ == "__main__":
    run()
