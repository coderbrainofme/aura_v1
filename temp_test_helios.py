"""
Temporary test script for the HeliosEngine.

This script demonstrates how to use the HeliosEngine and verifies its output
based on different mock inputs.
"""
import random
from typing import Dict, Any
from datetime import datetime, timezone
from decimal import Decimal

from aura.core.types import Candle, Timeframe
from aura.engines.macro_regime import HeliosEngine


def create_mock_candle(close: Decimal) -> Candle:
    """Creates a mock Candle object for testing."""
    return Candle(
        symbol="XAUUSD",
        timeframe=Timeframe.M15,
        time=datetime.now(timezone.utc),
        open=close - Decimal("1"),
        high=close + Decimal("1"),
        low=close - Decimal("1"),
        close=close,
        volume=1000,
    )


def create_mock_features() -> Dict[str, Any]:
    """Creates a mock features dictionary."""
    return {"pa.atr": random.uniform(1.0, 5.0)}


def main():
    """
    Runs a series of tests on the HeliosEngine.
    """
    print("--- Initializing HeliosEngine Test ---")
    engine = HeliosEngine()

    # --- Fill the engine's data buffers (deques) ---
    print("\n1. Populating engine with initial data...")
    for i in range(50):
        close_price = Decimal("1800") + Decimal(i) + Decimal(random.uniform(-5, 5))
        candle = create_mock_candle(close_price)
        features = create_mock_features()
        engine.update(candle, features)
    print("Engine populated.")

    # --- Test Case 1: RISK_ON ---
    print("\n2. Testing RISK_ON scenario...")
    candle = create_mock_candle(Decimal("1855"))
    features = create_mock_features()
    risk_on_context = engine.update(
        candle, features, news_sentiment=0.8, interest_rate=0.01
    )
    print(f"   Context Output: {risk_on_context}")
    assert risk_on_context["macro.regime"] == "RISK_ON"
    print("   ✅ RISK_ON assertion passed.")

    # --- Test Case 2: RISK_OFF ---
    print("\n3. Testing RISK_OFF scenario...")
    candle = create_mock_candle(Decimal("1860"))
    features = create_mock_features()
    risk_off_context = engine.update(
        candle, features, news_sentiment=-0.9, interest_rate=0.05
    )
    print(f"   Context Output: {risk_off_context}")
    assert risk_off_context["macro.regime"] == "RISK_OFF"
    print("   ✅ RISK_OFF assertion passed.")

    # --- Test Case 3: NEUTRAL ---
    print("\n4. Testing NEUTRAL scenario...")
    candle = create_mock_candle(Decimal("1862"))
    features = create_mock_features()
    neutral_context = engine.update(
        candle, features, news_sentiment=0.1, interest_rate=0.03
    )
    print(f"   Context Output: {neutral_context}")
    assert neutral_context["macro.regime"] == "NEUTRAL"
    print("   ✅ NEUTRAL assertion passed.")

    # --- Test Case 4: Market Regime ---
    print("\n5. Testing Market Regime determination...")
    # Create a strong uptrend candle
    candle = create_mock_candle(Decimal("2000")) # Significantly higher than previous closes
    features = create_mock_features()
    market_context = engine.update(candle, features)
    print(f"   Context Output: {market_context}")
    assert market_context["market.regime.trend"] == "UPTREND"
    print("   ✅ Market Regime (UPTREND) assertion passed.")


    print("\n--- HeliosEngine Test Completed Successfully ---")



if __name__ == "__main__":
    main()
