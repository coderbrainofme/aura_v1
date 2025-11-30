"""
Mock live backtest for MTF confluence strategy.

Simulates a streaming feed by processing H4 data in chunks and making decisions
bar-by-bar using the same logic as Clinical Trial v3.
"""

import argparse
import os
import random
import pandas as pd


def run_mock_live(h4_path: str, d1_path: str, chunk_size: int = 100, max_chunks: int | None = None):
    print(f"--- Mock Live Backtest (H4 feed) using {h4_path} ---")
    df_h4 = pd.read_parquet(h4_path)
    df_d1 = pd.read_parquet(d1_path)

    df_d1["date"] = pd.to_datetime(df_d1["time"]).dt.date
    df_h4["date"] = pd.to_datetime(df_h4["time"]).dt.date
    d1_context = df_d1[["date", "market.regime.trend"]].rename(columns={"market.regime.trend": "d1_trend"})
    df = pd.merge(df_h4, d1_context, on="date", how="left")
    df["d1_trend"] = df["d1_trend"].ffill()

    short_window, long_window = 10, 30
    df["sma_short"] = df["close"].rolling(window=short_window).mean()
    df["sma_long"] = df["close"].rolling(window=long_window).mean()
    df["sma_short_prev"] = df["sma_short"].shift(1)
    df["sma_long_prev"] = df["sma_long"].shift(1)

    bbp_col = "BBP_20_2.0_2.0"
    start_idx = random.randint(0, max(0, len(df) - chunk_size * (max_chunks or 1)))

    completed_trades = []
    active_trade = None
    processed = 0

    for chunk_start in range(start_idx, len(df), chunk_size):
        if max_chunks is not None and processed >= max_chunks:
            break
        chunk = df.iloc[chunk_start : chunk_start + chunk_size]
        print(f"\n-- Streaming chunk {processed+1} (rows {chunk_start}-{chunk_start + len(chunk) -1}) --")
        for _, row in chunk.iterrows():
            if active_trade:
                exit_reason = None
                if active_trade["side"] == "LONG":
                    if row["low"] <= active_trade["stop_loss"]:
                        exit_reason = "STOP_LOSS"
                    elif row["high"] >= active_trade["take_profit"]:
                        exit_reason = "TAKE_PROFIT"
                else:
                    if row["high"] >= active_trade["stop_loss"]:
                        exit_reason = "STOP_LOSS"
                    elif row["low"] <= active_trade["take_profit"]:
                        exit_reason = "TAKE_PROFIT"
                if exit_reason:
                    active_trade["exit_timestamp"] = row["time"]
                    active_trade["exit_price"] = (
                        active_trade["stop_loss"] if "STOP" in exit_reason else active_trade["take_profit"]
                    )
                    active_trade["outcome"] = 1 if "PROFIT" in exit_reason else -1
                    completed_trades.append(active_trade)
                    active_trade = None

            if active_trade:
                continue
            if pd.isna(row["sma_long"]) or pd.isna(row["pa.atr"]) or pd.isna(row["d1_trend"]):
                continue

            bull = row["sma_short"] > row["sma_long"] and row["sma_short_prev"] <= row["sma_long_prev"]
            bear = row["sma_short"] < row["sma_long"] and row["sma_short_prev"] >= row["sma_long_prev"]

            side = None
            if bull and row["d1_trend"] == "UPTREND" and not row["ict.bearish_fvg_mitigated"] and row[bbp_col] <= 1.0:
                side = "LONG"
            elif bear and row["d1_trend"] == "DOWNTREND" and not row["ict.bullish_fvg_mitigated"] and row[bbp_col] >= 0.0:
                side = "SHORT"

            if side:
                sl_distance = row["pa.atr"] * 1.5
                tp_distance = sl_distance * 1.5
                active_trade = {
                    "entry_timestamp": row["time"],
                    "entry_price": row["close"],
                    "side": side,
                    "stop_loss": row["close"] - sl_distance if side == "LONG" else row["close"] + sl_distance,
                    "take_profit": row["close"] + tp_distance if side == "LONG" else row["close"] - sl_distance,
                    "reason": "MTF Confluence (mock live)",
                }
                print(f"   NEW {side:<5} @ {row['time']}")

        processed += 1

    print(f"\nSimulation ended. Closed trades: {len(completed_trades)}")
    if not completed_trades:
        return
    results_df = pd.DataFrame(completed_trades)
    output_dir = "logs"
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_csv(os.path.join(output_dir, "mock_live_backtest_trades.csv"), index=False)
    wins = (results_df["outcome"] == 1).sum()
    losses = (results_df["outcome"] == -1).sum()
    print(f"Wins: {wins} | Losses: {losses} | Win Rate: {wins/len(results_df):.2%}")


def main():
    parser = argparse.ArgumentParser(description="Mock live backtest using H4 MTF confluence.")
    parser.add_argument("--h4", default="data/processed/XAUUSD/4h_validation_features.parquet")
    parser.add_argument("--d1", default="data/processed/XAUUSD/1d_features.parquet")
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--max-chunks", type=int, default=5)
    args = parser.parse_args()
    run_mock_live(args.h4, args.d1, chunk_size=args.chunk_size, max_chunks=args.max_chunks)


if __name__ == "__main__":
    main()
