"""
Build Unified MTF Dataset

This script loads feature-rich data for all specified timeframes,
combines them into a single DataFrame, and aligns them by time.
Columns are prefixed with their respective timeframes to avoid conflicts.
"""
import pandas as pd
import os

from aura.core.enums import Timeframe

def build_unified_mtf_dataset(symbol: str, timeframes: list[Timeframe], output_path: str):
    """
    Loads feature data for multiple timeframes, combines them, and saves the unified dataset.
    """
    print(f"--- Building Unified MTF Dataset for {symbol} ---")

    all_dfs = []
    for tf in timeframes:
        file_path = f"data/processed/{symbol}/{tf.value}_features.parquet"
        try:
            df = pd.read_parquet(file_path)
            df['time'] = pd.to_datetime(df['time']) # Ensure datetime objects
            
            # Prefix columns to avoid conflicts, except for 'time', 'symbol', 'timeframe'
            # Store original column names to be prefixed
            original_data_cols = [col for col in df.columns if col not in ['time', 'symbol', 'timeframe']]
            
            # Create a mapping for renaming
            rename_map = {col: f"{tf.value}_{col}" for col in original_data_cols}
            df = df.rename(columns=rename_map)
            
            # Select only the time column and the newly prefixed data columns
            cols_to_keep = ['time'] + list(rename_map.values())
            df = df[cols_to_keep]

            all_dfs.append({'tf': tf, 'df': df})
            print(f"   Loaded {len(df)} records for {tf.value}.")
        except FileNotFoundError:
            print(f"   Feature file not found for {tf.value}. Skipping.")
            continue
        except Exception as e:
            print(f"   Error loading or processing {tf.value} data: {e}. Skipping.")
            continue

    if not all_dfs:
        print("   No dataframes loaded. Aborting.")
        return

    # Start with the highest timeframe and merge lower timeframes into it
    # This ensures that lower timeframe data is aligned to the higher timeframe's timestamps
    # and then forward-filled.
    
    # Sort dataframes by timeframe interval (largest to smallest)
    timeframe_intervals = {
        Timeframe.D1: pd.Timedelta(days=1),
        Timeframe.H4: pd.Timedelta(hours=4),
        Timeframe.H1: pd.Timedelta(hours=1),
        Timeframe.M30: pd.Timedelta(minutes=30),
        Timeframe.M15: pd.Timedelta(minutes=15),
        Timeframe.M5: pd.Timedelta(minutes=5),
        Timeframe.M1: pd.Timedelta(minutes=1),
    }
    
    all_dfs.sort(key=lambda x: timeframe_intervals[x['tf']], reverse=True)

    unified_df = all_dfs[0]['df']
    for i in range(1, len(all_dfs)):
        unified_df = pd.merge_asof(
            unified_df,
            all_dfs[i]['df'],
            on='time',
            direction='backward', # Merge lower timeframe data that occurred at or before the higher timeframe candle
            allow_exact_matches=True
        )
    
    # Forward fill any remaining NaNs (e.g., for indicators that have lookback periods)
    unified_df.ffill(inplace=True)
    
    print(f"   Unified dataset created with {len(unified_df)} records and {len(unified_df.columns)} columns.")

    # Save the unified dataset
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    unified_df.to_parquet(output_path, index=False)
    print(f"   Unified MTF dataset saved to {output_path}")


def main():
    """
    Main function to build the unified MTF dataset.
    """
    symbol = "XAUUSD"
    timeframes_to_combine = [
        Timeframe.D1,
        Timeframe.H4,
        Timeframe.H1,
        Timeframe.M30,
        Timeframe.M15,
        Timeframe.M5,
        Timeframe.M1,
    ]
    output_file = f"data/processed/{symbol}/unified_mtf_features.parquet"
    
    build_unified_mtf_dataset(symbol, timeframes_to_combine, output_file)
    
    print("\n--- Unified MTF Dataset Building complete. ---")


if __name__ == "__main__":
    main()
