import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pprint import pprint

from aura.core.enums import Side, OrderStatus, Timeframe
from aura.core.types import TradeRecord
from aura.live.portfolio_manager import PortfolioManager
from aura.metrics.reconciliation import ReconciliationEngine

def run_reconciliation_test():
    """
    Tests the ReconciliationEngine to ensure it can correctly interact
    with the PortfolioManager and perform basic reconciliation checks.
    """
    print("--- Testing ReconciliationEngine ---")

    # 1. Instantiate a PortfolioManager
    portfolio_manager = PortfolioManager()
    print("Instantiated PortfolioManager.")

    # 2. Instantiate the ReconciliationEngine
    reconciliation_engine = ReconciliationEngine(portfolio_manager)
    print("Instantiated ReconciliationEngine.")

    # 3. Call reconcile initially (no closed trades)
    print("\nCalling reconcile (initially, no closed trades)...")
    events_initial = reconciliation_engine.reconcile()
    assert len(events_initial) == 0, f"Expected 0 events, got {len(events_initial)}"
    print("Verification PASSED: No SystemEvents generated with no closed trades.")

    # 4. Generate a sample TradeRecord, add it, and close it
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
    print(f"\nAdded trade {sample_trade_id} to PortfolioManager.")

    updated_trade_record = sample_trade_record.copy(update={
        "status": OrderStatus.CLOSED,
        "exit_price": Decimal("2010.0"),
        "exit_time": datetime.now(timezone.utc),
        "pnl": Decimal("10.0")
    })
    portfolio_manager.update_trade(updated_trade_record)
    print(f"Closed trade {sample_trade_id} in PortfolioManager.")

    # 5. Call reconcile again (with closed trades)
    print("\nCalling reconcile (with closed trades)...")
    events_after_close = reconciliation_engine.reconcile()
    assert len(events_after_close) == 0, f"Expected 0 events, got {len(events_after_close)}"
    print("Verification PASSED: No SystemEvents generated (as expected for current implementation).")

    print("\nAll ReconciliationEngine tests passed successfully!")

if __name__ == "__main__":
    run_reconciliation_test()
