"""
MTF Loser Surgery: Find multi-timeframe correlations in losing trades.

This script loads the unified MTF feature dataset and performs a base strategy
simulation on a primary timeframe (e.g., H4). It then analyzes only the
losing trades, looking for correlations with features from ALL timeframes
in the unified dataset to identify multi-timeframe patterns that could be
used as filters.
"""
import pandas as pd
import numpy as np
import os

def run_mtf_loser_surgery(unified_features_path: str, primary_timeframe: str = '4h'):
    """
    Performs loser surgery on a unified MTF dataset.
    """
    print(f"--- MTF Loser Surgery on {unified_features_path} (Primary TF: {primary_timeframe}) ---")

    # 1. Load Unified MTF Data
    try:
        df = pd.read_parquet(unified_features_path)
        if df.empty:
            print("   Unified MTF feature data is empty. Aborting.")
            return
        df['time'] = pd.to_datetime(df['time'])
        print(f"   Loaded {len(df)} records with unified MTF features.")
    except FileNotFoundError:
        print(f"   Unified MTF feature file not found at {unified_features_path}. Aborting.")
        return

    # 2. Define and Run Base Strategy (e.g., SMA Crossover on primary_timeframe)
    # We need to ensure the primary timeframe's OHLCV and indicators are available
    # and correctly prefixed.
    
    # Extract primary timeframe's OHLCV for strategy calculation
    tf_prefix = f"{primary_timeframe}_"
    atr_col = f"{tf_prefix}pa.atr" # Define atr_col here
    ohlcv_cols = {
        f"{tf_prefix}open": "open",
        f"{tf_prefix}high": "high",
        f"{tf_prefix}low": "low",
        f"{tf_prefix}close": "close",
        f"{tf_prefix}volume": "volume",
    }
    # Check if primary timeframe columns exist
    if not all(col in df.columns for col in ohlcv_cols.keys()):
        print(f"   Missing OHLCV columns for primary timeframe '{primary_timeframe}'. Aborting.")
        return

    # Create temporary columns for SMA calculation
    df['open'] = df[f"{tf_prefix}open"]
    df['high'] = df[f"{tf_prefix}high"]
    df['low'] = df[f"{tf_prefix}low"]
    df['close'] = df[f"{tf_prefix}close"]
    df['volume'] = df[f"{tf_prefix}volume"]

    short_window = 10
    long_window = 30
    
    df['sma_short'] = df['close'].rolling(window=short_window).mean()
    df['sma_long'] = df['close'].rolling(window=long_window).mean()
    df['sma_short_prev'] = df['sma_short'].shift(1)
    df['sma_long_prev'] = df['sma_long'].shift(1)
    print(f"   Calculated Base Strategy Indicators (SMA {short_window}, {long_window}) on {primary_timeframe}.")

    # Debugging: Check for NaN values in critical columns
    print(f"   NaNs in {tf_prefix}pa.atr: {df[atr_col].isna().sum()}")
    print(f"   NaNs in sma_long: {df['sma_long'].isna().sum()}")
    print(f"   NaNs in sma_short_prev: {df['sma_short_prev'].isna().sum()}")
    print(f"   NaNs in sma_long_prev: {df['sma_long_prev'].isna().sum()}")
    print("\n   DataFrame Head (first 5 rows):")
    print(df[['time', 'close', 'sma_short', 'sma_long', 'sma_short_prev', 'sma_long_prev', atr_col]].head())
    print("\n")

    # Calculate ATR for risk management (using primary timeframe's ATR)
    atr_col = f"{tf_prefix}pa.atr"
    if atr_col not in df.columns:
        print(f"   Missing ATR column '{atr_col}' for primary timeframe. Aborting.")
        return

    # 3. Simulate Base Strategy
    completed_trades = []
    active_trade = None
    print("   Simulating base strategy to identify trades...")

    for i, row in df.iterrows():
        # Manage Active Trade
        if active_trade:
            exit_reason = None
            if active_trade['side'] == 'LONG':
                if row['low'] <= active_trade['stop_loss']: exit_reason = 'STOP_LOSS'
                elif row['high'] >= active_trade['take_profit']: exit_reason = 'TAKE_PROFIT'
            elif active_trade['side'] == 'SHORT':
                if row['high'] >= active_trade['stop_loss']: exit_reason = 'STOP_LOSS'
                elif row['low'] <= active_trade['take_profit']: exit_reason = 'TAKE_PROFIT'
            
            if exit_reason:
                active_trade['exit_timestamp'] = row['time']
                active_trade['exit_price'] = active_trade['stop_loss'] if 'STOP' in exit_reason else active_trade['take_profit']
                active_trade['outcome'] = 1 if 'PROFIT' in exit_reason else -1 # This line assigns outcome
                completed_trades.append(active_trade)
                print(f"   Trade closed: {active_trade['side']} at {row['time']} with {exit_reason}")
                active_trade = None
        
        # Check for New Signals
        if not active_trade:
            if pd.isna(row['sma_long']) or pd.isna(row[atr_col]):
                continue

            is_bullish_crossover = row['sma_short'] > row['sma_long'] and row['sma_short_prev'] <= row['sma_long_prev']
            is_bearish_crossover = row['sma_short'] < row['sma_long'] and row['sma_short_prev'] >= row['sma_long_prev']
            
            side = None
            if is_bullish_crossover:
                side = 'LONG'
            elif is_bearish_crossover:
                side = 'SHORT'

            if side:
                sl_distance = row[atr_col] * 1.5
                tp_distance = sl_distance * 1.5
                
                active_trade = {
                    "entry_timestamp": row['time'],
                    "entry_price": row['close'],
                    "side": side,
                    "stop_loss": row['close'] - sl_distance if side == 'LONG' else row['close'] + sl_distance,
                    "take_profit": row['close'] + tp_distance if side == 'LONG' else row['close'] - sl_distance,
                    "reason": f"SMA({short_window})/SMA({long_window}) Crossover on {primary_timeframe}",
                    "outcome": None, # Initialize outcome
                }
                # Add all MTF features as context
                for col in df.columns:
                    if col not in ['time', 'open', 'high', 'low', 'close', 'volume', 'sma_short', 'sma_long', 'sma_short_prev', 'sma_long_prev']:
                        active_trade[f"context_{col}"] = row[col]
                
                completed_trades.append(active_trade)
                print(f"      - NEW {side:<5} @ {str(row['time'].date())} | Entry: {active_trade['entry_price']:.2f} | SL: {active_trade['stop_loss']:.2f} | TP: {active_trade['take_profit']:.2f}")

    print(f"\n   Simulation complete. Logged {len(completed_trades)} potential trades.")
    
    # 4. Filter for Losing Trades and Analyze
    if not completed_trades:
        print("   No trades were completed. Nothing to analyze.")
        return
        
    trade_log_df = pd.DataFrame(completed_trades)
    
    # Filter out trades that were not completed (outcome is None)
    trade_log_df = trade_log_df.dropna(subset=['outcome'])

    print(f"   Total completed trades: {len(trade_log_df)}")
    print(f"   Winning trades: {len(trade_log_df[trade_log_df['outcome'] == 1])}")
    print(f"   Losing trades: {len(trade_log_df[trade_log_df['outcome'] == -1])}")
    
    losers_df = trade_log_df[trade_log_df['outcome'] == -1].copy()
    
    if losers_df.empty:
        print("   No losing trades found. Nothing to analyze.")
        return
    
    total_losers = len(losers_df)
    print(f"   Analyzing {total_losers} losing trades for MTF patterns...")

    # --- Dynamic MTF Feature Analysis ---
    print("\n--- MTF Feature Analysis for Losing Trades ---")
    
    # Identify all context columns
    context_cols = [col for col in losers_df.columns if col.startswith('context_')]
    
    if not context_cols:
        print("   No context columns found for analysis.")
        return

    # Analyze each context column
    for col in context_cols:
        print(f"\nAnalysis for {col}:")
        # For numerical columns, describe statistics
        if pd.api.types.is_numeric_dtype(losers_df[col]):
            print(losers_df[col].describe())
            # Optionally, look for outliers or specific ranges
            # e.g., if col is an RSI, what's the distribution for losers?
        # For categorical columns, count value occurrences
        elif pd.api.types.is_string_dtype(losers_df[col]) or pd.api.types.is_categorical_dtype(losers_df[col]):
            print(losers_df[col].value_counts(normalize=True))
            # Look for values that are disproportionately high in losers
        else:
            print(f"   (Skipping analysis for unsupported dtype: {losers_df[col].dtype})")

    print("\n--- MTF Loser Surgery complete. ---")


def main():
    """
    Main function to run the MTF loser surgery.
    """
    unified_features_file = "data/processed/XAUUSD/unified_mtf_features.parquet"
    # We'll use H4 as the primary timeframe for the base strategy
    run_mtf_loser_surgery(unified_features_file, primary_timeframe='4h')
    
    print("\n--- MTF Loser Surgery complete. ---")


if __name__ == "__main__":
    main()
