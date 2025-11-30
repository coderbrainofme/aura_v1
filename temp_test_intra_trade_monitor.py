import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pprint import pprint

from aura.core.enums import Side, OrderStatus, Timeframe
from aura.core.types import Candle, TradeRecord, ObservationEvent
from aura.live.portfolio_manager import PortfolioManager
from aura.live.intra_trade_monitor import IntraTradeMonitor

# Missing import for pd.Timedelta
import pandas as pd

def run_intra_trade_monitor_test():
    """
    Tests the IntraTradeMonitor to ensure it can correctly monitor
    open trades.
    """
    print("--- Testing IntraTradeMonitor Engine ---")

    # 1. Instantiate a PortfolioManager
    portfolio_manager = PortfolioManager()
    print("Instantiated PortfolioManager.")

    # 2. Generate a sample TradeRecord and add it to the PortfolioManager
    sample_signal_id = uuid.uuid4()
    sample_trade_id = uuid.uuid4()
    sample_trade_record = TradeRecord(
        id=sample_trade_id,
        signal_id=sample_signal_id,
        user_id="TEST_USER",
        symbol="XAUUSD",
        side=Side.LONG,
        status=OrderStatus.OPEN,
        size=1.0,
        entry_price=Decimal("2000.0"),
        bar_time=datetime.now(timezone.utc),
        entry_time=datetime.now(timezone.utc),
    )
    portfolio_manager.add_trade(sample_trade_record)
    print(f"Added trade {sample_trade_id} to PortfolioManager.")

    # 3. Instantiate the IntraTradeMonitor
    intra_trade_monitor = IntraTradeMonitor(portfolio_manager)
    print("Instantiated IntraTradeMonitor.")

    # 4. Generate a sample Candle
    current_candle = Candle(
        symbol="XAUUSD",
        timeframe=Timeframe.M15,
        time=datetime.now(timezone.utc) + pd.Timedelta(minutes=15),
        open=Decimal("2001.0"),
        high=Decimal("2005.0"),
        low=Decimal("1999.0"),
        close=Decimal("2003.0"),
        volume=100.0
    )
    print("\nGenerated sample current candle.")

    # 5. Call the update method of the IntraTradeMonitor
    print("Calling IntraTradeMonitor update...")
    observations = intra_trade_monitor.update(current_candle)
    print("IntraTradeMonitor update complete.")

    # 6. Verify that no unexpected observations are generated
    assert len(observations) == 0, f"Expected 0 observations, but got {len(observations)}"
    print("\nVerification PASSED: No unexpected observations generated.")

    # Verify trade is still open
    assert len(portfolio_manager.get_open_trades()) == 1
    assert portfolio_manager.get_open_trades()[0].id == sample_trade_id
    print("Verification PASSED: Trade is still open in PortfolioManager.")

    print("\nAll IntraTradeMonitor tests passed successfully!")

if __name__ == "__main__":
    run_intra_trade_monitor_test()
