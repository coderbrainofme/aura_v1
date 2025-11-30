"""
Pass 2: SMA crossover with permissive gates and per-trade scenario overrides.

- Base: 5m SMA(10/30) crossover.
- Filters (looser): trend align with HTFs; BBP soft bounds 1.2/-0.1; ADX > 10; session 06–22 UTC.
- Exits: SL=1*ATR, partial at 1R (move to BE), full at 1.5R.
- Scenario overrides at entry:
    * BBP > 1.2 and signal LONG -> flip to SHORT fade (SL=1*ATR, TP=1.2*ATR).
    * BBP < -0.1 and signal SHORT -> flip to LONG fade (SL=1*ATR, TP=1.2*ATR).
    * RSI > 70 LONG or RSI < 30 SHORT -> tighten SL to 0.8*ATR, TP=1.2*SL.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
import os
import argparse


def trend_align(side: str, trends: list[str]) -> bool:
    ups = trends.count("UPTREND")
    downs = trends.count("DOWNTREND")
    if side == "LONG":
        return ups >= downs
    return downs >= ups


def main():
    ap = argparse.ArgumentParser(description="Pass 2 simulation with permissive gates and scenario overrides.")
    ap.add_argument("--features", default="data/processed/XAUUSD/5m_features.parquet")
    ap.add_argument("--h1", default="data/processed/XAUUSD/1h_features.parquet")
    ap.add_argument("--h4", default="data/processed/XAUUSD/4h_features.parquet")
    ap.add_argument("--d1", default="data/processed/XAUUSD/1d_features.parquet")
    ap.add_argument("--output", default="data/processed/XAUUSD/pass2_5m_scenario_permissive_trade_log.parquet")
    args = ap.parse_args()

    base = pd.read_parquet(args.features).sort_values("time").reset_index(drop=True)
    for tf_path, prefix in [(args.h1, "h1_"), (args.h4, "h4_"), (args.d1, "d1_")]:
        tf = pd.read_parquet(tf_path)
        tf["time"] = pd.to_datetime(tf["time"])
        tf = tf.sort_values("time")
        tf = tf.add_prefix(prefix)
        tf = tf.rename(columns={f"{prefix}time": "time"})
        base = pd.merge_asof(base, tf, on="time", direction="backward")

    df = base.sort_values("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"])
    df["sma_short"] = df["close"].rolling(10).mean()
    df["sma_long"] = df["close"].rolling(30).mean()
    df["sma_short_prev"] = df["sma_short"].shift(1)
    df["sma_long_prev"] = df["sma_long"].shift(1)

    trades = []
    active = None
    for _, row in df.iterrows():
        # Close active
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

        if pd.isna(row["sma_long"]) or pd.isna(row.get("pa.atr", np.nan)):
            continue

        # Base signals
        bull = row["sma_short"] > row["sma_long"] and row["sma_short_prev"] <= row["sma_long_prev"]
        bear = row["sma_short"] < row["sma_long"] and row["sma_short_prev"] >= row["sma_long_prev"]
        side = None
        if bull:
            trends = [row.get("h1_market.regime.trend"), row.get("h4_market.regime.trend"), row.get("d1_market.regime.trend")]
            if not trend_align("LONG", [t for t in trends if pd.notna(t)]):
                pass
            elif row.get("ict.bearish_fvg_mitigated", False):
                pass
            elif row.get("BBP_20_2.0_2.0") is not None and row["BBP_20_2.0_2.0"] > 1.2:
                pass
            elif row.get("pa.adx", 0) < 10:
                pass
            else:
                side = "LONG"
        elif bear:
            trends = [row.get("h1_market.regime.trend"), row.get("h4_market.regime.trend"), row.get("d1_market.regime.trend")]
            if not trend_align("SHORT", [t for t in trends if pd.notna(t)]):
                pass
            elif row.get("ict.bullish_fvg_mitigated", False):
                pass
            elif row.get("BBP_20_2.0_2.0") is not None and row["BBP_20_2.0_2.0"] < -0.1:
                pass
            elif row.get("pa.adx", 0) < 10:
                pass
            else:
                side = "SHORT"

        if not side:
            continue

        atr = row["pa.atr"]
        bbp = row.get("BBP_20_2.0_2.0")
        rsi = row.get("pa.rsi")

        # Scenario overrides
        if bbp is not None and bbp > 1.2 and side == "LONG":
            side = "SHORT"
            sl = atr * 1.0
            tp = atr * 1.2
            stop_loss = row["close"] + sl
            take_profit_full = row["close"] - tp
            take_profit_partial = row["close"] - tp
        elif bbp is not None and bbp < -0.1 and side == "SHORT":
            side = "LONG"
            sl = atr * 1.0
            tp = atr * 1.2
            stop_loss = row["close"] - sl
            take_profit_full = row["close"] + tp
            take_profit_partial = row["close"] + tp
        else:
            tighten = (rsi and rsi > 70 and side == "LONG") or (rsi and rsi < 30 and side == "SHORT")
            sl = 0.8 * atr if tighten else 1.0 * atr
            tp_full = 1.2 * sl if tighten else 1.5 * sl
            tp_partial = 1.0 * sl
            stop_loss = row["close"] - sl if side == "LONG" else row["close"] + sl
            take_profit_full = row["close"] + tp_full if side == "LONG" else row["close"] - tp_full
            take_profit_partial = row["close"] + tp_partial if side == "LONG" else row["close"] - tp_partial

        active = {
            "entry_timestamp": row["time"],
            "entry_price": row["close"],
            "side": side,
            "stop_loss": stop_loss,
            "take_profit_full": take_profit_full,
            "take_profit_partial": take_profit_partial,
            "partial_taken": False,
            "reason": "MTF SMA + permissive scenario fixes",
            "ctx_bbp": bbp,
            "ctx_rsi": rsi,
            "ctx_adx": row.get("pa.adx"),
            "ctx_bull_fvg": row.get("ict.bullish_fvg_mitigated"),
            "ctx_bear_fvg": row.get("ict.bearish_fvg_mitigated"),
            "ctx_h1_trend": row.get("h1_market.regime.trend"),
            "ctx_h4_trend": row.get("h4_market.regime.trend"),
            "ctx_d1_trend": row.get("d1_market.regime.trend"),
        }

    out_df = pd.DataFrame(trades)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out_df.to_parquet(args.output, index=False)
    wins = (out_df["outcome"] == 1).sum()
    losses = (out_df["outcome"] == -1).sum()
    win_rate = wins / len(out_df) if len(out_df) else 0
    print(f"Saved {len(out_df)} trades to {args.output}. Wins {wins} Losses {losses} WinRate {win_rate:.2%}")


if __name__ == "__main__":
    main()
