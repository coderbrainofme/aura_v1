import pandas as pd
from pathlib import Path
from aura.data.ingest import load_ohlcv_csv
from aura.core.enums import Timeframe

file_path = Path('data/raw/XAUUSD/4h.csv')
symbol = "XAUUSD"
timeframe = Timeframe.H4

try:
    # Load data using the robust load_ohlcv_csv function
    candles = load_ohlcv_csv(file_path, symbol=symbol, timeframe=timeframe)
    
    # Convert list of Candle objects to DataFrame for further processing
    historical_data_df = pd.DataFrame([c.model_dump() for c in candles])

    # Print the combined date and time strings before conversion
    print("Combined date and time strings (first 10):")
    combined_strings = historical_data_df["time"].astype(str)
    for i, s in enumerate(combined_strings.head(10)):
        print(f"  Row {i}: '{s}'")

    # Attempt to parse the timestamp
    historical_data_df["timestamp"] = pd.to_datetime(
        historical_data_df["time"],
        format='%Y-%m-%d %H:%M',
        errors="coerce",
        utc=True,
    )
    print("\nTimestamp parsing successful!")
    print(historical_data_df.head())

except Exception as e:
    print(f"\nAn unexpected error occurred: {e}")
    import traceback
    traceback.print_exc()
