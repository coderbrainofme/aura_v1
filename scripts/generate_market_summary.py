"""
Generates a statistical summary for a given clean dataset.
"""
import os
import pandas as pd

from aura.data.atlas_store import AtlasStore
from aura.core.enums import Timeframe

def generate_summary(symbol: str, timeframe: Timeframe, store: AtlasStore):
    """
    Loads clean data, computes stats, and writes a markdown summary.
    """
    print(f"--- Generating summary for {symbol} {timeframe.value} ---")

    # 1. Load Data
    try:
        candles = store.load_candles(symbol, timeframe)
        if not candles:
            print(f"   No clean data found for {symbol} {timeframe.value}. Skipping.")
            return
        print(f"   Loaded {len(candles)} cleaned candles.")
    except FileNotFoundError:
        print(f"   No clean data file found for {symbol} {timeframe.value}. Skipping.")
        return

    # 2. Convert to DataFrame for analysis
    df = pd.DataFrame([c.model_dump() for c in candles])
    df['close'] = df['close'].astype(float)
    df['high'] = df['high'].astype(float)
    df['low'] = df['low'].astype(float)
    df['volume'] = df['volume'].astype(float)
    df['daily_range'] = df['high'] - df['low']

    # 3. Compute Statistics
    start_date = df['time'].min().strftime('%Y-%m-%d')
    end_date = df['time'].max().strftime('%Y-%m-%d')
    total_candles = len(df)
    
    price_stats = df['close'].describe()
    volume_stats = df['volume'].describe()
    range_stats = df['daily_range'].describe()

    # 4. Format Output
    summary_md = f"""
# Market Summary: {symbol} {timeframe.value}

- **Date Range:** {start_date} to {end_date}
- **Total Candles:** {total_candles:,}

---

### Price (Close) Statistics

| Metric | Value |
|---|---|
| Mean   | ${price_stats['mean']:,.2f} |
| Std Dev| ${price_stats['std']:,.2f} |
| Min    | ${price_stats['min']:,.2f} |
| 25%    | ${price_stats['25%']:,.2f} |
| 50%    | ${price_stats['50%']:,.2f} |
| 75%    | ${price_stats['75%']:,.2f} |
| Max    | ${price_stats['max']:,.2f} |

---

### Volume Statistics

| Metric | Value |
|---|---|
| Mean   | {volume_stats['mean']:,.0f} |
| Min    | {volume_stats['min']:,.0f} |
| Max    | {volume_stats['max']:,.0f} |

---

### Daily Range (High - Low) Statistics

| Metric | Value |
|---|---|
| Mean   | ${range_stats['mean']:,.2f} |
| Std Dev| ${range_stats['std']:,.2f} |
| Min    | ${range_stats['min']:,.2f} |
| Max    | ${range_stats['max']:,.2f} |

"""

    # 5. Write to file
    output_dir = "market_summaries"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{symbol}_{timeframe.value}_summary.md")
    
    with open(output_path, "w") as f:
        f.write(summary_md)
    
    print(f"   Successfully wrote summary to {output_path}")


def main():
    """
    Main function to generate summaries for specified markets.
    """
    store = AtlasStore()
    
    # For this task, we are only focusing on XAUUSD D1
    generate_summary("XAUUSD", Timeframe.D1, store)
    
    print("\n--- Market summary generation complete. ---")


if __name__ == "__main__":
    main()
