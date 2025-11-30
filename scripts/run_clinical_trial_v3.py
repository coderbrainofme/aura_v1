"""
Clinical Trial v3: MTF Confluence Strategy

This script runs the final clinical trial on the "unseen" H4 validation data.

The strategy is a confluence of H4 signals and D1 context:
- Timeframe: H4
- Base Signal: 10/30 SMA Crossover.
- H4 Filter 1 (FVG): Do NOT trade if an opposing FVG has been recently mitigated.
- H4 Filter 2 (BBP): Do NOT trade if the price is already outside the Bollinger Bands.
- D1 Filter (Trend Confluence): Only take a trade if its direction matches the trend on the Daily chart.
"""
import pandas as pd
import numpy as np
import os

def run_clinical_trial_v3(h4_features_path: str, d1_features_path: str):
    """
    Loads H4 and D1 feature data and runs the MTF confluence strategy.
    """
    print(f"--- Clinical Trial v3 using {h4_features_path} ---")

    # 1. Load Data
    try:
        df_h4 = pd.read_parquet(h4_features_path)
        df_d1 = pd.read_parquet(d1_features_path)
        print(f"   Loaded {len(df_h4)} H4 records and {len(df_d1)} D1 records.")
    except FileNotFoundError as e:
        print(f"   Data file not found: {e}. Aborting.")
        return

    # 2. Prepare and Merge D1 Trend Data
    df_d1['date'] = pd.to_datetime(df_d1['time']).dt.date
    df_h4['date'] = pd.to_datetime(df_h4['time']).dt.date
    
    d1_context = df_d1[['date', 'market.regime.trend']].rename(columns={'market.regime.trend': 'd1_trend'})
    
    df = pd.merge(df_h4, d1_context, on='date', how='left')
    df['d1_trend'].fillna(method='ffill', inplace=True) # Forward fill trend for weekends/holidays
    print("   Merged D1 trend context into H4 data.")

    # 3. Calculate H4 Strategy Indicators
    short_window = 10
    long_window = 30
    
    df['sma_short'] = df['close'].rolling(window=short_window).mean()
    df['sma_long'] = df['close'].rolling(window=long_window).mean()
    df['sma_short_prev'] = df['sma_short'].shift(1)
    df['sma_long_prev'] = df['sma_long'].shift(1)
    print(f"   Calculated H4 Indicators (SMA {short_window}, {long_window}).")

    # 4. Iterate and Simulate with MTF Confluence Filters
    completed_trades = []
    active_trade = None
    print("   Iterating through data with MTF Confluence Filters...")

    bbp_col = "BBP_20_2.0_2.0"  # pandas-ta BB% column generated in feature pipeline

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
                active_trade['outcome'] = 1 if 'PROFIT' in exit_reason else -1
                completed_trades.append(active_trade)
                active_trade = None
        
        # Check for New Signals with all filters
        if not active_trade:
            if pd.isna(row['sma_long']) or pd.isna(row['pa.atr']) or pd.isna(row['d1_trend']):
                continue

            is_bullish_crossover = row['sma_short'] > row['sma_long'] and row['sma_short_prev'] <= row['sma_long_prev']
            is_bearish_crossover = row['sma_short'] < row['sma_long'] and row['sma_short_prev'] >= row['sma_long_prev']
            
            side = None
            # --- MTF CONFLUENCE FILTER LOGIC ---
            if (is_bullish_crossover 
                and row['d1_trend'] == 'UPTREND'                          # D1 Filter
                and not row['ict.bearish_fvg_mitigated']                 # H4 FVG Filter
                and row[bbp_col] <= 1.0):                               # H4 BBP Filter
                side = 'LONG'
            elif (is_bearish_crossover 
                  and row['d1_trend'] == 'DOWNTREND'                     # D1 Filter
                  and not row['ict.bullish_fvg_mitigated']               # H4 FVG Filter
                  and row[bbp_col] >= 0.0):                             # H4 BBP Filter
                side = 'SHORT'
            # ------------------------------------

            if side:
                sl_distance = row['pa.atr'] * 1.5
                tp_distance = sl_distance * 1.5
                
                active_trade = {
                    "entry_timestamp": row['time'],
                    "entry_price": row['close'],
                    "side": side,
                    "stop_loss": row['close'] - sl_distance if side == 'LONG' else row['close'] + sl_distance,
                    "take_profit": row['close'] + tp_distance if side == 'LONG' else row['close'] - sl_distance,
                    "reason": f"MTF Confluence",
                }
                print(f"      - NEW {side:<5} @ {str(row['time'].date())}")

    print(f"\n   Simulation complete. Logged {len(completed_trades)} completed trades.")
    
    # 5. Analyze and Save Results
    if not completed_trades:
        print("   No trades were completed on the validation set.")
        return
        
    results_df = pd.DataFrame(completed_trades)
    output_dir = "data/processed/XAUUSD"
    output_path = os.path.join(output_dir, "clinical_trial_v3_trade_log.parquet")
    results_df.to_parquet(output_path, index=False)
    print(f"   Full trade log saved to {output_path}")

    wins = results_df[results_df['outcome'] == 1]
    losses = results_df[results_df['outcome'] == -1]
    win_rate = len(wins) / len(results_df) if len(results_df) > 0 else 0
    
    print("\n--- Clinical Trial v3 Summary ---")
    print(f"Total Trades: {len(results_df)}")
    print(f"Wins:         {len(wins)}")
    print(f"Losses:       {len(losses)}")
    print(f"Win Rate:     {win_rate:.2%}")


def main():
    h4_file = "data/processed/XAUUSD/4h_validation_features.parquet"
    d1_file = "data/processed/XAUUSD/1d_features.parquet"
    run_clinical_trial_v3(h4_file, d1_file)
    
    print("\n--- Clinical Trial v3 complete. ---")


if __name__ == "__main__":
    main()
