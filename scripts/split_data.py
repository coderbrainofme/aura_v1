"""
Splits a clean dataset into two halves for discovery and validation.
"""
import pandas as pd
import os

from aura.data.atlas_store import AtlasStore
from aura.core.enums import Timeframe

def split_dataset(symbol: str, timeframe: Timeframe, store: AtlasStore):
    """
    Loads a clean dataset, splits it 50/50, and saves both halves.
    """
    print(f"--- Splitting data for {symbol} {timeframe.value} ---")

    # 1. Load Clean Data
    try:
        candles = store.load_candles(symbol, timeframe)
        if not candles:
            print("   No clean data found. Aborting.")
            return
        df = pd.DataFrame([c.model_dump() for c in candles])
        print(f"   Loaded {len(df)} clean candles.")
    except FileNotFoundError:
        print(f"   No clean data file found. Aborting.")
        return

    # 2. Split the DataFrame
    split_point = len(df) // 2
    discovery_df = df.iloc[:split_point]
    validation_df = df.iloc[split_point:]
    print(f"   Split into discovery ({len(discovery_df)} rows) and validation ({len(validation_df)} rows).")

    # 3. Save both halves
    output_dir = f"data/clean/{symbol}"
    os.makedirs(output_dir, exist_ok=True)
    
    discovery_path = os.path.join(output_dir, f"{timeframe.value}_discovery.parquet")
    validation_path = os.path.join(output_dir, f"{timeframe.value}_validation.parquet")

    # Convert enum columns to strings before saving
    discovery_df['timeframe'] = discovery_df['timeframe'].astype(str)
    validation_df['timeframe'] = validation_df['timeframe'].astype(str)

    discovery_df.to_parquet(discovery_path, index=False)
    validation_df.to_parquet(validation_path, index=False)

    print(f"   Saved discovery set to {discovery_path}")
    print(f"   Saved validation set to {validation_path}")


def main():
    """
    Main function to run the data splitting.
    """
    store = AtlasStore()
    
    # For this task, we are splitting the H4 data
    split_dataset("XAUUSD", Timeframe.H4, store)
    
    print("\n--- Data splitting complete. ---")


if __name__ == "__main__":
    main()
