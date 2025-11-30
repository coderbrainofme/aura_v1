"""
This script demonstrates the usage of the CerberusDataGuard.

It creates dummy historical candle data, including some with intentional issues,
validates them using the CerberusDataGuard, and prints the results.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import List

from aura.core.types import Candle, Timeframe
from aura.engines.cerberus_data_guard import CerberusDataGuard


def create_dummy_candles_with_issues(num_candles: int = 20) -> List[Candle]:
    """
    Creates a list of dummy historical candles, including some with issues.
    """
    candles: List[Candle] = []
    start_time = datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc)
    price = Decimal("100.00")

    for i in range(num_candles):
        time = start_time + timedelta(minutes=15 * i)
        open_price = price
        close_price = price + Decimal(str(i % 5 - 2)) # Simulate some price movement
        high_price = max(open_price, close_price) + Decimal("0.5")
        low_price = min(open_price, close_price) - Decimal("0.5")
        volume = float(1000 + i * 10)

        # Introduce issues
        if i == 5: # Missing candle
            time += timedelta(minutes=15)
        if i == 7: # Duplicate candle
            time = candles[-1].time
        if i == 10: # Price anomaly
            close_price = price + Decimal("50.00") # Large jump
        if i == 12: # Zero volume
            volume = 0
        if i == 15: # Abnormally high volume
            volume = 1000000

        candles.append(
            Candle(
                symbol="XAUUSD",
                timeframe=Timeframe.M15,
                time=time,
                open=open_price,
                high=high_price,
                low=low_price,
                close=close_price,
                volume=volume,
            )
        )
        price = close_price # Update price for next candle
    return candles


def run():
    """
    Demonstrates the functionality of the CerberusDataGuard.
    """
    print("--- Demonstrating CerberusDataGuard ---")

    # Create dummy historical candles with issues
    historical_candles = create_dummy_candles_with_issues(num_candles=20)

    # Instantiate the CerberusDataGuard
    data_guard = CerberusDataGuard()

    # Validate the candles
    cleaned_candles, issues = data_guard.validate_candles(historical_candles)

    print(f"\n--- Validation Results ---")
    print(f"Original candles: {len(historical_candles)}")
    print(f"Cleaned candles: {len(cleaned_candles)}")
    print(f"Detected issues: {len(issues)}")

    if issues:
        print("\n--- Detected Issues ---")
        for issue in issues:
            print(f"  [{issue.severity}] {issue.issue_type} at {issue.timestamp}: {issue.description}")
    else:
        print("\nNo issues detected.")

    print("\n--- CerberusDataGuard Demonstration Complete ---")


if __name__ == "__main__":
    run()
