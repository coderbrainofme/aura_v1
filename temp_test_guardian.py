import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pprint import pprint

from aura.core.enums import Side, OrderStatus, Timeframe, RiskCode
from aura.core.types import Candle, TradeRecord, RiskEvent
from aura.live.portfolio_manager import PortfolioManager
from aura.risk.guardian import Guardian
from aura.engines.prometheus import SovereignSignal # Needed to create a sample signal

import pandas as pd # Added import for pd.Timedelta

def run_guardian_test():
    """
    Tests the Guardian engine to ensure it can correctly evaluate risk
    and generate RiskEvents.
    """
    print("--- Testing Guardian Engine ---")

    # 1. Instantiate a PortfolioManager
    portfolio_manager = PortfolioManager()
    print("Instantiated PortfolioManager.")

    # 2. Instantiate the Guardian with a low max_open_trades limit
    guardian = Guardian(portfolio_manager, max_open_trades=1)
    print(f"Instantiated Guardian with max_open_trades={guardian.max_open_trades}.")

    # 3. Generate a sample TradeRecord and add it to the PortfolioManager
    sample_signal_id_1 = uuid.uuid4()
    sample_trade_id_1 = uuid.uuid4()
    sample_trade_record_1 = TradeRecord(
        id=sample_trade_id_1,
        signal_id=sample_signal_id_1,
        user_id="TEST_USER",
        symbol="XAUUSD",
        side=Side.LONG,
        status=OrderStatus.OPEN,
        size=1.0,
        entry_price=Decimal("2000.0"),
        bar_time=datetime.now(timezone.utc),
        entry_time=datetime.now(timezone.utc),
    )
    portfolio_manager.add_trade(sample_trade_record_1)
    print(f"Added trade {sample_trade_id_1} to PortfolioManager (now 1 open trade).")

    # 4. Generate a sample SovereignSignal (for evaluation)
    sample_signal_id_2 = uuid.uuid4()
    sample_signal_2 = SovereignSignal(
        signal_id=str(sample_signal_id_2),
        timestamp=datetime.now(timezone.utc),
        symbol="XAUUSD",
        timeframe=Timeframe.M15,
        side=Side.SHORT,
        confidence=0.8,
        narrative="Test signal",
        setup_type="Test",
        entry_plan={"type": "market"},
        invalidation_conditions="None",
    )
    print(f"Generated sample SovereignSignal {sample_signal_id_2}.")

    # 5. Generate a sample Candle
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

    # 6. Call the evaluate_risk method of the Guardian
    print("Calling Guardian.evaluate_risk...")
    risk_events = guardian.evaluate_risk(current_candle, new_signal=sample_signal_2)
    print("Guardian.evaluate_risk complete.")

    # 7. Verify that RiskEvents are generated
    assert len(risk_events) == 2, f"Expected 2 RiskEvents, but got {len(risk_events)}"
    
    over_trading_event = next((e for e in risk_events if e.risk_code == RiskCode.OVER_TRADING), None)
    cooldown_event = next((e for e in risk_events if e.risk_code == RiskCode.COOLDOWN_TRIGGERED), None)

    assert over_trading_event is not None, "OVER_TRADING RiskEvent not found."
    assert cooldown_event is not None, "COOLDOWN_TRIGGERED RiskEvent not found."
    assert cooldown_event.signal_id == sample_signal_id_2, "COOLDOWN_TRIGGERED event should reference the new signal."

    print("\n--- Generated RiskEvents ---")
    for event in risk_events:
        pprint(event.dict())

    print("\nVerification PASSED: Guardian correctly generated RiskEvents for max open trades.")

    print("\nAll Guardian tests passed successfully!")

if __name__ == "__main__":
    run_guardian_test()
