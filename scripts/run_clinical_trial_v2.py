"""
Clinical Trial v2: Backtest of Micro-Strategy 2.0

This script runs a "clinical trial" backtest on the second, more refined
micro-strategy.

Micro-Strategy 2.0:
- Signal: 10/30 SMA Crossover.
- Filter 1 (Trend): Only trade if the signal direction matches the market trend.
- Filter 2 (ICT FVG): Do not trade if an opposing FVG has been recently mitigated.
- Risk: 1.5R SL, 1.5:1 R:R target.
"""
import pandas as pd
import numpy as np
import os

def run_clinical_trial_v2(features_path: str):
    """
    Loads feature data and runs the refined micro-strategy v2.
    """
    print(f"--- Clinical Trial v2 using {features_path} ---")

    # 1. Load Enriched Data
    try:
        df = pd.read_parquet(features_path)
        print(f"   Loaded {len(df)} records with enriched features.")
    except FileNotFoundError:
        print(f"   Feature data file not found. Aborting.")
        return

    # 2. Calculate Indicators
    short_window = 10
    long_window = 30
    atr_window = 14
    
    high_low = df['high'] - df['low']
    high_close_prev = np.abs(df['high'] - df['close'].shift())
    low_close_prev = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    df['atr'] = tr.rolling(window=atr_window).mean()

    df['sma_short'] = df['close'].rolling(window=short_window).mean()
    df['sma_long'] = df['close'].rolling(window=long_window).mean()
    
    df['sma_short_prev'] = df['sma_short'].shift(1)
    df['sma_long_prev'] = df['sma_long'].shift(1)
    print(f"   Calculated Indicators.")

    # 3. Iterate and Simulate with the combined filters
    completed_trades = []
    active_trade = None
    print("   Iterating through data with Trend + FVG Filters...")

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
                active_trade['exit_timestamp'] = row['timestamp']
                active_trade['exit_price'] = active_trade['stop_loss'] if 'STOP' in exit_reason else active_trade['take_profit']
                active_trade['outcome'] = 1 if 'PROFIT' in exit_reason else -1
                completed_trades.append(active_trade)
                active_trade = None
        
        # Check for New Signals with the combined filters
        if not active_trade:
            if pd.isna(row['sma_long']) or pd.isna(row['atr']):
                continue

            is_bullish_crossover = row['sma_short'] > row['sma_long'] and row['sma_short_prev'] <= row['sma_long_prev']
            is_bearish_crossover = row['sma_short'] < row['sma_long'] and row['sma_short_prev'] >= row['sma_long_prev']
            
            side = None
            # --- COMBINED FILTER LOGIC ---
            if (is_bullish_crossover 
                and row['market.regime.trend'] == 'UPTREND' 
                and not row['ict.bearish_fvg_mitigated']):
                side = 'LONG'
            elif (is_bearish_crossover 
                  and row['market.regime.trend'] == 'DOWNTREND' 
                  and not row['ict.bullish_fvg_mitigated']):
                side = 'SHORT'
            # ---------------------------

            if side:
                sl_distance = row['atr'] * 1.5
                tp_distance = sl_distance * 1.5
                
                active_trade = {
                    "entry_timestamp": row['timestamp'],
                    "entry_price": row['close'],
                    "side": side,
                    "stop_loss": row['close'] - sl_distance if side == 'LONG' else row['close'] + sl_distance,
                    "take_profit": row['close'] + tp_distance if side == 'LONG' else row['close'] - sl_distance,
                    "reason": f"SMA Crossover with Trend+FVG Filter",
                }
                print(f"      - NEW {side:<5} @ {str(row['timestamp'].date())}")

    print(f"\n   Simulation complete. Logged {len(completed_trades)} completed trades.")
    
    # 4. Analyze and Save Results
    if not completed_trades:
        print("   No trades were completed.")
        return
        
    results_df = pd.DataFrame(completed_trades)
    output_dir = "data/processed/XAUUSD"
    output_path = os.path.join(output_dir, "clinical_trial_v2_trade_log.parquet")
    results_df.to_parquet(output_path, index=False)
    print(f"   Full trade log saved to {output_path}")

    wins = results_df[results_df['outcome'] == 1]
    losses = results_df[results_df['outcome'] == -1]
    win_rate = len(wins) / len(results_df) if len(results_df) > 0 else 0
    
    print("\n--- Clinical Trial v2 Summary ---")
    print(f"Total Trades: {len(results_df)}")
    print(f"Wins:         {len(wins)}")
    print(f"Losses:       {len(losses)}")
    print(f"Win Rate:     {win_rate:.2%}")


def main():
    features_file = "data/processed/XAUUSD/1d_features.parquet"
    run_clinical_trial_v2(features_file)
    
    print("\n--- Clinical Trial v2 complete. ---")


if __name__ == "__main__":
    main()
