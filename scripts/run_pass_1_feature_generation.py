"""
Pass 1: Feature Generation (Bulk Processing)

This script runs the first pass of the backtesting strategy. It loads clean
candle data and uses the ProgrammaticDecoderEngine to generate a rich set
of features in a single, efficient bulk operation.
"""
import os
import pandas as pd
import numpy as np

from aura.data.atlas_store import AtlasStore
from aura.core.enums import Timeframe
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine

def run_feature_generation(input_path: str, output_path: str):
    """
    Loads clean data from a parquet file, generates features, and saves the enriched data.
    """
    print(f"--- Pass 1: Feature Generation for {input_path} ---")

    # 1. Load Clean Data
    try:
        df = pd.read_parquet(input_path)
        # The dataframe is already clean, but we ensure dtypes for processing
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        print(f"   Loaded {len(df)} clean candles from {input_path}.")
    except FileNotFoundError:
        print(f"   Input data file not found at {input_path}. Aborting.")
        return

    # 2. Initialize and run the main decoder engine
    decoder_engine = ProgrammaticDecoderEngine()
    print("   Initialized ProgrammaticDecoderEngine.")
    
    print("   Generating features in bulk...")
    enriched_df = decoder_engine.process_dataframe(df.copy()) # Use .copy() to avoid SettingWithCopyWarning
    print("   Bulk feature generation complete.")

    # 4. Add Market Regime Trend (formerly Helios)
    sma_period = 200
    enriched_df['sma_200'] = enriched_df['close'].rolling(window=sma_period).mean()
    enriched_df['market.regime.trend'] = np.where(enriched_df['close'] > enriched_df['sma_200'], 'UPTREND', 'DOWNTREND')
    enriched_df.drop(columns=['sma_200'], inplace=True)
    print(f"   Added Market Regime Trend (SMA {sma_period}).")

    # 5. Save Enriched Data
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # an additional step to fix enums is no longer needed if we load from parquet
    # as they were already converted to strings.
    
    enriched_df.to_parquet(output_path, index=False)
    print(f"   Successfully saved enriched data with {len(enriched_df.columns)} columns to {output_path}")


def main():
    """
    Main function to run the feature generation pass for all timeframes.
    """
    store = AtlasStore()
    symbol = "XAUUSD"

    timeframes_to_process = [
        Timeframe.D1,
        Timeframe.H4,
        Timeframe.H1,
        Timeframe.M30,
        Timeframe.M15,
        Timeframe.M5,
        Timeframe.M1,
    ]

    for tf in timeframes_to_process:
        print(f"\n--- Generating features for {symbol} {tf.value} ---")
        
        # Load clean data from AtlasStore
        candles = store.load_candles(symbol, tf)
        if not candles:
            print(f"No clean candles found for {symbol} {tf.value}. Skipping.")
            continue
        
        df = pd.DataFrame([c.model_dump() for c in candles])
        df['timeframe'] = df['timeframe'].astype(str) # Ensure timeframe is string for temp file

        # Create a temporary directory for the input file if it doesn't exist
        temp_dir = "data/clean/XAUUSD"
        os.makedirs(temp_dir, exist_ok=True)
        input_file = os.path.join(temp_dir, f"{tf.value}_temp.parquet")
        df.to_parquet(input_file, index=False)

        output_file = f"data/processed/{symbol}/{tf.value}_features.parquet"
        run_feature_generation(input_file, output_file)
        
        # Clean up temp file
        os.remove(input_file)
    
    print("\n--- Pass 1: All Timeframe Feature Generation complete. ---")


if __name__ == "__main__":
    main()
