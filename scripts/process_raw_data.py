"""
Processes raw data from `data/raw` into clean, validated data in `data/clean`.
"""
import os
import glob
import pandas as pd
from decimal import Decimal
from datetime import datetime
from pathlib import Path

from aura.data.ingest import load_ohlcv_csv
from aura.data.cerberus import validate_and_clean
from aura.data.atlas_store import AtlasStore
from aura.core.enums import Timeframe


def process_file(file_path: str, store: AtlasStore):
    """
    Reads, validates, and stores data from a single raw file.
    """
    print(f"--- Processing file: {file_path} ---")
    try:
        # Extract symbol and timeframe from path
        parts = file_path.split(os.sep)
        symbol = parts[-2]
        timeframe_val = os.path.splitext(parts[-1])[0]
        timeframe = Timeframe(timeframe_val)

        # 1. Ingest Data
        raw_candles = load_ohlcv_csv(Path(file_path), symbol, timeframe)
        if not raw_candles:
            print(f"   No candles found in {file_path}. Skipping.")
            return

        print(f"   Ingested {len(raw_candles)} raw candles.")

        # 2. Validate Data
        cleaned_candles, validation = validate_and_clean(
            raw_candles, symbol=symbol, timeframe=timeframe.value
        )
        print(
            f"   Validation: {validation.error_count} error(s), "
            f"{validation.warning_count} warning(s)."
        )
        if validation.issues:
            for issue in validation.issues[:5]:
                print(f"      - [{issue.severity}] {issue.issue_type}: {issue.message}")
        if validation.quarantined:
            print("   Dataset quarantined due to critical issues. Skipping.")
            return
        
        if not cleaned_candles:
            print(f"   No valid candles remaining after cleaning. Skipping.")
            return

        # 3. Store Data
        store.save_candles(symbol, timeframe, cleaned_candles)
        print(f"   Successfully saved {len(cleaned_candles)} cleaned candles to AtlasStore.")

    except Exception as e:
        print(f"   ERROR: Failed to process {file_path}. Reason: {e}")


def main():
    """
    Main function to find and process all raw data files for all timeframes.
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
        target_file = f"data/raw/{symbol}/{tf.value}.csv"
        if not os.path.exists(target_file):
            print(f"Target file not found: {target_file}. Skipping {tf.value}.")
            continue
        process_file(target_file, store)
    
    print("\n--- Raw data processing complete. ---")


if __name__ == "__main__":
    main()
