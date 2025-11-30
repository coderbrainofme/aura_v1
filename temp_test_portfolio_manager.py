import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pprint import pprint

from aura.core.enums import Side, OrderStatus, Timeframe
from aura.core.types import TradeRecord
from aura.live.portfolio_manager import PortfolioManager

def run_portfolio_manager_test():
    """
    Tests the PortfolioManager to ensure it can correctly add, update,
    and manage TradeRecords.
    """
    print("--- Testing PortfolioManager Engine ---")

    # 1. Generate a sample TradeRecord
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
    print("Generated sample TradeRecord:")
    pprint(sample_trade_record.dict())

    # 2. Instantiate the PortfolioManager
    portfolio_manager = PortfolioManager()

    # 3. Add the TradeRecord to the manager
    print("\nAdding trade to PortfolioManager...")
    portfolio_manager.add_trade(sample_trade_record)

    # 4. Verify that the trade is in open_trades
    open_trades = portfolio_manager.get_open_trades()
    assert len(open_trades) == 1
    assert open_trades[0].id == sample_trade_id
    print(f"Verification PASSED: Trade {sample_trade_id} found in open trades.")

    # 5. Update the TradeRecord to CLOSED status
    print("\nUpdating trade status to CLOSED...")
    updated_trade_record = sample_trade_record.copy(update={
        "status": OrderStatus.CLOSED,
        "exit_price": Decimal("2010.0"),
        "exit_time": datetime.now(timezone.utc),
        "pnl": Decimal("10.0")
    })
    portfolio_manager.update_trade(updated_trade_record)

    # 6. Verify that the trade is moved to closed_trades
    open_trades_after_close = portfolio_manager.get_open_trades()
    closed_trades = portfolio_manager.get_closed_trades()
    assert len(open_trades_after_close) == 0
    assert len(closed_trades) == 1
    assert closed_trades[0].id == sample_trade_id
    assert closed_trades[0].status == OrderStatus.CLOSED
    print(f"Verification PASSED: Trade {sample_trade_id} moved to closed trades.")

    # Test total exposure (simplified)
    print(f"\nTotal exposure: {portfolio_manager.get_total_exposure()}")
    assert portfolio_manager.get_total_exposure() == 0.0 # Should be 0 as trade is closed

    print("\nAll PortfolioManager tests passed successfully!")

if __name__ == "__main__":
    run_portfolio_manager_test()
