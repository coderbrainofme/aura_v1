"""
This script demonstrates the usage of the ProgrammaticDecodersEngine.

It creates dummy historical candle data, instantiates the engine, and
generates features for the latest candle.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import List

from aura.core.types import Candle, Timeframe
from aura.engines.programmatic_decoders import ProgrammaticDecodersEngine


def create_dummy_candles(num_candles: int = 100) -> List[Candle]:
    """
    Creates a list of dummy historical candles.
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
    Demonstrates the functionality of the ProgrammaticDecodersEngine.
    """
    print("--- Demonstrating ProgrammaticDecodersEngine ---")

    # Create dummy historical candles
    historical_candles = create_dummy_candles(num_candles=100)

    # Instantiate the ProgrammaticDecodersEngine
    decoder_engine = ProgrammaticDecodersEngine()

    # Generate features for the latest candle
    features = decoder_engine.generate_features(historical_candles)

    print(f"\nGenerated features for the latest candle ({historical_candles[-1].time}):")
    for key, value in features.items():
        print(f"  {key}: {value}")

    print("\n--- ProgrammaticDecodersEngine Demonstration Complete ---")


if __name__ == "__main__":
    run()
