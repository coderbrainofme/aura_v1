"""
Brain-like gate simulation on 15m using D1 context and loser-surgery filters.

Uses unified_mtf_features.parquet to pull 15m features and D1 trend, runs
SMA crossover entries gated by:
 - D1 trend alignment
 - FVG mitigation filter
 - BBP extremes filter
Logs trades to logs/brain_gate_15m_trade_log.csv (mock live-style).
"""
from __future__ import annotations
import pandas as pd
import os


def run_brain_gate(unified_path: str, output_path: str, short_window: int = 10, long_window: int = 30):
    df = pd.read_parquet(unified_path)
    df = df.sort_values("time").reset_index(drop=True)

    # Extract 15m slice and D1 trend
    cols_15m = [c for c in df.columns if c.startswith("15m_")]
    if not cols_15m:
        print("No 15m columns found.")
        return
    d1_trend_col = "1d_market.regime.trend"
    if d1_trend_col not in df.columns:
        print("No D1 trend column found.")
        return

    data = pd.DataFrame({
        "time": pd.to_datetime(df["time"]),
        "open": df["15m_open"],
        "high": df["15m_high"],
        "low": df["15m_low"],
        "close": df["15m_close"],
        "volume": df["15m_volume"],
        "bbp": df.get("15m_BBP_20_2.0_2.0"),
        "atr": df.get("15m_pa.atr"),
        "bull_fvg": df.get("15m_ict.bullish_fvg_mitigated"),
        "bear_fvg": df.get("15m_ict.bearish_fvg_mitigated"),
        "d1_trend": df[d1_trend_col],
    })

    data["sma_short"] = data["close"].rolling(short_window).mean()
    data["sma_long"] = data["close"].rolling(long_window).mean()
    data["sma_short_prev"] = data["sma_short"].shift(1)
    data["sma_long_prev"] = data["sma_long"].shift(1)
    data["d1_trend"] = data["d1_trend"].ffill()

    trades = []
    active = None
    for _, row in data.iterrows():
        if active:
            exit_reason = None
            if active["side"] == "LONG":
                if row["low"] <= active["stop_loss"]:
                    exit_reason = "STOP_LOSS"
                elif row["high"] >= active["take_profit"]:
                    exit_reason = "TAKE_PROFIT"
            else:
                if row["high"] >= active["stop_loss"]:
                    exit_reason = "STOP_LOSS"
                elif row["low"] <= active["take_profit"]:
                    exit_reason = "TAKE_PROFIT"
            if exit_reason:
                active["exit_timestamp"] = row["time"]
                active["exit_price"] = active["stop_loss"] if "STOP" in exit_reason else active["take_profit"]
                active["outcome"] = 1 if "PROFIT" in exit_reason else -1
                active["exit_reason"] = exit_reason
                trades.append(active)
                active = None

        if active:
            continue
        if pd.isna(row["sma_long"]) or pd.isna(row["atr"]) or pd.isna(row["d1_trend"]):
            continue

        bull = row["sma_short"] > row["sma_long"] and row["sma_short_prev"] <= row["sma_long_prev"]
        bear = row["sma_short"] < row["sma_long"] and row["sma_long_prev"] <= row["sma_short_prev"]

        side = None
        if bull and row["d1_trend"] == "UPTREND" and not row.get("bear_fvg", False) and (pd.isna(row["bbp"]) or row["bbp"] <= 1.0):
            side = "LONG"
        elif bear and row["d1_trend"] == "DOWNTREND" and not row.get("bull_fvg", False) and (pd.isna(row["bbp"]) or row["bbp"] >= 0.0):
            side = "SHORT"

        if side:
            sl = row["atr"] * 1.5
            tp = sl * 1.5
            active = {
                "entry_timestamp": row["time"],
                "entry_price": row["close"],
                "side": side,
                "stop_loss": row["close"] - sl if side == "LONG" else row["close"] + sl,
                "take_profit": row["close"] + tp if side == "LONG" else row["close"] - sl,
                "reason": "Brain gate 15m (SMA x D1 trend x FVG/BBP)",
            }

    print(f"Completed trades: {len(trades)}")
    if not trades:
        return
    df_out = pd.DataFrame(trades)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_out.to_csv(output_path, index=False)
    wins = (df_out["outcome"] == 1).sum()
    losses = (df_out["outcome"] == -1).sum()
    print(f"Wins {wins} Losses {losses} WinRate {wins/len(df_out):.2%}")


def main():
    run_brain_gate(
        unified_path="data/processed/XAUUSD/unified_mtf_features.parquet",
        output_path="logs/brain_gate_15m_trade_log.csv",
    )


if __name__ == "__main__":
    main()
