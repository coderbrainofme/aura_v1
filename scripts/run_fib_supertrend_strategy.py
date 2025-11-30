"""
MTF Fib + Supertrend strategy on 5m with neutral-regime handling.

Bias:
- H1 Supertrend direction + H4/D1 trend majority.

Neutral regime handling (mid-RSI 40-60 and BBP 0-1):
- Skip if BOTH FVG flags are true.
- Require HTF bias; if none, skip.
- Entry only on Donchian breakout (20-bar high/low) with ADX rising; exits: SL=0.8*ATR, TP=1R, no trail.

Trending regime:
- Trigger: 5m supertrend in bias direction AND price in Fib 38.2–61.8 pullback of last swing.
- Filters: skip opposing mitigated FVG; ADX>15; session 06–22 UTC.
- Exits: SL at swing low/high minus/plus 0.2*range or 0.8*ATR; TP1=1R (BE), TP2=1.8R.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
import argparse
import os


def load_tf(path: str, prefix: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.sort_values("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"])
    df = df.add_prefix(prefix)
    df = df.rename(columns={f"{prefix}time": "time"})
    return df


def trend_align(side: str, trends: list[str]) -> bool:
    ups = trends.count("UPTREND")
    downs = trends.count("DOWNTREND")
    if side == "LONG":
        return ups >= downs
    return downs >= ups


def compute_swing_levels(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    highs = df["high"].rolling(lookback).max()
    lows = df["low"].rolling(lookback).min()
    df["swing_high"] = highs
    df["swing_low"] = lows
    df["swing_range"] = df["swing_high"] - df["swing_low"]
    df["fib_382"] = df["swing_high"] - 0.382 * df["swing_range"]
    df["fib_618"] = df["swing_high"] - 0.618 * df["swing_range"]
    df["donchian_high"] = df["high"].rolling(20).max()
    df["donchian_low"] = df["low"].rolling(20).min()
    return df


def main():
    ap = argparse.ArgumentParser(description="MTF Fib + Supertrend with neutral handling on 5m")
    ap.add_argument("--features", default="data/processed/XAUUSD/5m_features.parquet")
    ap.add_argument("--h1", default="data/processed/XAUUSD/1h_features.parquet")
    ap.add_argument("--h4", default="data/processed/XAUUSD/4h_features.parquet")
    ap.add_argument("--d1", default="data/processed/XAUUSD/1d_features.parquet")
    ap.add_argument("--output", default="data/processed/XAUUSD/pass2_5m_fib_supertrend_trade_log.parquet")
    args = ap.parse_args()

    base = pd.read_parquet(args.features).sort_values("time").reset_index(drop=True)
    base["time"] = pd.to_datetime(base["time"])
    for path, prefix in [(args.h1, "h1_"), (args.h4, "h4_"), (args.d1, "d1_")]:
        tf = load_tf(path, prefix)
        base = pd.merge_asof(base, tf, on="time", direction="backward")

    df = base.copy()
    df = compute_swing_levels(df, lookback=20)
    df["time"] = pd.to_datetime(df["time"])

    trades = []
    active = None
    for _, row in df.iterrows():
        if active:
            exit_reason = None
            if active["side"] == "LONG":
                if row["low"] <= active["stop_loss"]:
                    exit_reason = "STOP_LOSS"
                elif row["high"] >= active["take_profit_full"]:
                    exit_reason = "TAKE_PROFIT_FULL"
                elif row["high"] >= active["take_profit_partial"] and not active.get("partial_taken"):
                    active["partial_taken"] = True
                    active["stop_loss"] = max(active["stop_loss"], active["entry_price"])
            else:
                if row["high"] >= active["stop_loss"]:
                    exit_reason = "STOP_LOSS"
                elif row["low"] <= active["take_profit_full"]:
                    exit_reason = "TAKE_PROFIT_FULL"
                elif row["low"] <= active["take_profit_partial"] and not active.get("partial_taken"):
                    active["partial_taken"] = True
                    active["stop_loss"] = min(active["stop_loss"], active["entry_price"])
            if exit_reason:
                active["exit_timestamp"] = row["time"]
                active["exit_price"] = active["stop_loss"] if "STOP" in exit_reason else active["take_profit_full"]
                active["outcome"] = 1 if "TAKE_PROFIT" in exit_reason else -1
                active["exit_reason"] = exit_reason
                trades.append(active)
                active = None

        if active:
            continue

        # Session filter
        hour = row["time"].hour
        if hour < 6 or hour > 22:
            continue

        # Required fields
        if pd.isna(row.get("pa.atr")) or pd.isna(row.get("pa.supertrend_dir")):
            continue

        h1_st = row.get("h1_pa.supertrend_dir")
        h4_trend = row.get("h4_market.regime.trend")
        d1_trend = row.get("d1_market.regime.trend")
        trends = [t for t in [h4_trend, d1_trend] if pd.notna(t)]
        st5_dir = row.get("pa.supertrend_dir")

        bbp = row.get("BBP_20_2.0_2.0")
        rsi = row.get("pa.rsi")
        adx = row.get("pa.adx", 0)
        bull_fvg = row.get("ict.bullish_fvg_mitigated", False)
        bear_fvg = row.get("ict.bearish_fvg_mitigated", False)

        side = None
        # Neutral regime?
        neutral = (bbp is not None and 0 <= bbp <= 1) and (rsi is not None and 40 <= rsi <= 60)
        if neutral:
            # Skip if dual FVG flags
            if bull_fvg and bear_fvg:
                continue
            # Require HTF bias via H1 ST + H4/D1 trend\n            if h1_st is None or st5_dir is None:\n                continue\n            if h1_st > 0 and trend_align(\"LONG\", trends):\n                # breakout only\n                if adx >= 12 and row[\"close\"] > row.get(\"donchian_high\", np.nan):\n                    side = \"LONG\"\n            if h1_st < 0 and trend_align(\"SHORT\", trends):\n                if adx >= 12 and row[\"close\"] < row.get(\"donchian_low\", np.nan):\n                    side = \"SHORT\"\n            if side:\n                sl = 0.8 * row[\"pa.atr\"]\n                tp_full = 1.0 * sl\n                tp_partial = 1.0 * sl\n        else:\n            # Trending logic\n            if h1_st is None or st5_dir is None:\n                continue\n            if st5_dir > 0 and h1_st > 0 and trend_align(\"LONG\", trends):\n                if row[\"close\"] <= row.get(\"fib_382\", np.nan) and row[\"close\"] >= row.get(\"fib_618\", np.nan):\n                    if adx >= 15 and not bear_fvg:\n                        side = \"LONG\"\n            if st5_dir < 0 and h1_st < 0 and trend_align(\"SHORT\", trends):\n                if row[\"close\"] >= row.get(\"fib_382\", np.nan) and row[\"close\"] <= row.get(\"fib_618\", np.nan):\n                    if adx >= 15 and not bull_fvg:\n                        side = \"SHORT\"\n            if side:\n                swing_low = row.get(\"swing_low\")\n                swing_high = row.get(\"swing_high\")\n                atr = row[\"pa.atr\"]\n                if side == \"LONG\":\n                    sl = swing_low - 0.2 * (swing_high - swing_low) if pd.notna(swing_low) and pd.notna(swing_high) else row[\"close\"] - 0.8 * atr\n                    tp_full = row[\"close\"] + 1.8 * atr\n                    tp_partial = row[\"close\"] + 1.0 * atr\n                else:\n                    sl = swing_high + 0.2 * (swing_high - swing_low) if pd.notna(swing_low) and pd.notna(swing_high) else row[\"close\"] + 0.8 * atr\n                    tp_full = row[\"close\"] - 1.8 * atr\n                    tp_partial = row[\"close\"] - 1.0 * atr\n+\n+        if side:\n+            if side == \"LONG\":\n+                stop_loss = row[\"close\"] - sl if neutral else sl\n+                take_profit_full = row[\"close\"] + tp_full if neutral else tp_full\n+                take_profit_partial = row[\"close\"] + tp_partial if neutral else tp_partial\n+            else:\n+                stop_loss = row[\"close\"] + sl if neutral else sl\n+                take_profit_full = row[\"close\"] - tp_full if neutral else tp_full\n+                take_profit_partial = row[\"close\"] - tp_partial if neutral else tp_partial\n+\n+            active = {\n+                \"entry_timestamp\": row[\"time\"],\n+                \"entry_price\": row[\"close\"],\n+                \"side\": side,\n+                \"stop_loss\": stop_loss,\n+                \"take_profit_full\": take_profit_full,\n+                \"take_profit_partial\": take_profit_partial,\n+                \"partial_taken\": False,\n+                \"reason\": \"Fib+Supertrend\" if not neutral else \"Neutral breakout\",\n+                \"ctx_bbp\": bbp,\n+                \"ctx_rsi\": rsi,\n+                \"ctx_adx\": adx,\n+                \"ctx_bull_fvg\": bull_fvg,\n+                \"ctx_bear_fvg\": bear_fvg,\n+                \"ctx_h1_st\": h1_st,\n+                \"ctx_h4_trend\": h4_trend,\n+                \"ctx_d1_trend\": d1_trend,\n+                \"ctx_neutral\": neutral,\n+            }\n+\n+    out_df = pd.DataFrame(trades)\n+    os.makedirs(os.path.dirname(args.output), exist_ok=True)\n+    out_df.to_parquet(args.output, index=False)\n+    wins = (out_df[\"outcome\"] == 1).sum()\n+    losses = (out_df[\"outcome\"] == -1).sum()\n+    win_rate = wins / len(out_df) if len(out_df) else 0\n+    print(f\"Saved {len(out_df)} trades to {args.output}. Wins {wins} Losses {losses} WinRate {win_rate:.2%}\")\n+\n+\n+if __name__ == \"__main__\":\n+    main()\n*** End Patch!*\
