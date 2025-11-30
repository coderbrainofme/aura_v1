"""
This script demonstrates the usage of the VisualCNNEngine in dummy mode.

It creates dummy historical candle data, processes them using the
VisualCNNEngine, and prints the generated dummy CNN features.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import List
import pandas as pd
import numpy as np

from aura.core.types import Candle, Timeframe
from aura.engines.visual_cnn import VisualCNNEngine


def create_dummy_candles(num_candles: int = 10) -> List[Candle]:
    """
    Creates a list of dummy historical candles.
    """
    candles: List[Candle] = []
    start_time = datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc)
    price = Decimal("100.00")

    for i in range(num_candles):
        time = start_time + timedelta(minutes=15 * i)
        open_price = price
        close_price = price + Decimal(str(i % 3 - 1)) # Simulate some price movement
        high_price = max(open_price, close_price) + Decimal("0.2")
        low_price = min(open_price, close_price) - Decimal("0.2")
        volume = float(1000 + i * 50)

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
    Demonstrates the functionality of the VisualCNNEngine in dummy mode.
    """
    print("--- Demonstrating VisualCNNEngine (DUMMY mode) ---")

    # Create dummy historical candles
    historical_candles = create_dummy_candles(num_candles=10)

    # Convert to DataFrame as expected by process_ohlcv_data (even in dummy mode)
    df = pd.DataFrame([c.model_dump() for c in historical_candles])
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")

    # Instantiate the VisualCNNEngine in dummy mode for demo
    cnn_engine = VisualCNNEngine(allow_dummy=True)

    # Generate dummy CNN features
    cnn_embedding, cnn_pattern_tag, image_id, image_path = cnn_engine.process_ohlcv_data(df)

    print(f"\n--- Generated Dummy CNN Features ---")
    print(f"CNN Embedding (first 5 elements): {cnn_embedding[:5]}...")
    print(f"CNN Pattern Tag: {cnn_pattern_tag}")
    print(f"Image ID: {image_id}")
    print(f"Image Path: {image_path}")

    print("\n--- VisualCNNEngine Demonstration Complete ---")


if __name__ == "__main__":
    run()
