"""
Phase 1 probe families: generate lots of trades for loser mining.

Families:
- trend_pullback: HTF trend align (H4/D1), SMA20 bias, pullback via BBP (0-0.8 for longs, 0.2-1.2 for shorts), ADX>10.
- mean_revert_fade: ADX<12 and BBP extreme (>(1.05) short, <(-0.05) long).
- momentum_breakout: ADX>18 and Donchian(48) breakout.
- asia_range_breakout: breakout of Asia session high/low during London/NY.

All trades log context; exits: SL=1*ATR (0.8 for fade), TP_full=1.5*ATR (1.2 for fade), partial at 1R.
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


def run():
    ap = argparse.ArgumentParser(description="Run probe families to generate trades.")
    ap.add_argument("--features", default="data/processed/XAUUSD/5m_features_sessions.parquet")
    ap.add_argument("--h4", default="data/processed/XAUUSD/4h_features.parquet")
    ap.add_argument("--d1", default="data/processed/XAUUSD/1d_features.parquet")
    ap.add_argument("--output", default="data/processed/XAUUSD/probe_families_trade_log.parquet")
    args = ap.parse_args()

    base = pd.read_parquet(args.features).sort_values("time").reset_index(drop=True)
    base["time"] = pd.to_datetime(base["time"])
    for path, prefix in [(args.h4, "h4_"), (args.d1, "d1_")]:
        tf = load_tf(path, prefix)
        base = pd.merge_asof(base, tf, on="time", direction="backward")

    df = base.copy()
    df["sma20"] = df["close"].rolling(20).mean()
    df["donch_high_48"] = df["high"].rolling(48).max()
    df["donch_low_48"] = df["low"].rolling(48).min()

    trades = []
    active = {f: None for f in ["trend_pullback", "mean_revert_fade", "momentum_breakout", "asia_breakout"]}
    asia_high = None
    asia_low = None
    last_day = None

    for _, row in df.iterrows():
        day = row["time"].date()
        session = row.get("session")

        # Manage Asia range daily reset
        if day != last_day:
            asia_high = None
            asia_low = None
            last_day = day

        # Build Asia range
        if session == "asia":
            asia_high = row["high"] if asia_high is None else max(asia_high, row["high"])
            asia_low = row["low"] if asia_low is None else min(asia_low, row["low"])

        # Update active trades
        for fam, trade in list(active.items()):
            if trade:
                exit_reason = None
                if trade["side"] == "LONG":
                    if row["low"] <= trade["stop_loss"]:
                        exit_reason = "STOP_LOSS"
                    elif row["high"] >= trade["take_profit_full"]:
                        exit_reason = "TAKE_PROFIT_FULL"
                    elif row["high"] >= trade["take_profit_partial"] and not trade.get("partial_taken"):
                        trade["partial_taken"] = True
                        trade["stop_loss"] = max(trade["stop_loss"], trade["entry_price"])
                else:
                    if row["high"] >= trade["stop_loss"]:
                        exit_reason = "STOP_LOSS"
                    elif row["low"] <= trade["take_profit_full"]:
                        exit_reason = "TAKE_PROFIT_FULL"
                    elif row["low"] <= trade["take_profit_partial"] and not trade.get("partial_taken"):
                        trade["partial_taken"] = True
                        trade["stop_loss"] = min(trade["stop_loss"], trade["entry_price"])
                if exit_reason:
                    trade["exit_timestamp"] = row["time"]
                    trade["exit_price"] = trade["stop_loss"] if "STOP" in exit_reason else trade["take_profit_full"]
                    trade["outcome"] = 1 if "TAKE_PROFIT" in exit_reason else -1
                    trade["exit_reason"] = exit_reason
                    trades.append(trade)
                    active[fam] = None

        # Entry logic
        if pd.isna(row.get("pa.atr")) or pd.isna(row.get("BBP_20_2.0_2.0")):
            continue

        adx = row.get("pa.adx", 0)
        bbp = row.get("BBP_20_2.0_2.0")
        rsi = row.get("pa.rsi")
        h4_trend = row.get("h4_market.regime.trend")
        d1_trend = row.get("d1_market.regime.trend")
        trends = [t for t in [h4_trend, d1_trend] if pd.notna(t)]
        bear_fvg = row.get("ict.bearish_fvg_mitigated", False)
        bull_fvg = row.get("ict.bullish_fvg_mitigated", False)

        # trend_pullback
        if active["trend_pullback"] is None:
            if h4_trend == "UPTREND" or d1_trend == "UPTREND":
                if row["close"] > row.get("sma20", np.nan) and 0 <= bbp <= 0.8 and adx > 10 and not bear_fvg:
                    atr = row["pa.atr"]
                    sl = atr
                    active["trend_pullback"] = {
                        "family": "trend_pullback",
                        "entry_timestamp": row["time"],
                        "entry_price": row["close"],
                        "side": "LONG",
                        "stop_loss": row["close"] - sl,
                        "take_profit_full": row["close"] + 1.5 * sl,
                        "take_profit_partial": row["close"] + 1.0 * sl,
                        "partial_taken": False,
                        "ctx_bbp": bbp,
                        "ctx_rsi": rsi,
                        "ctx_adx": adx,
                        "ctx_trends": str(trends),
                    }
            if h4_trend == "DOWNTREND" or d1_trend == "DOWNTREND":
                if row["close"] < row.get("sma20", np.nan) and 0.2 <= bbp <= 1.2 and adx > 10 and not bull_fvg:
                    atr = row["pa.atr"]
                    sl = atr
                    active["trend_pullback"] = {
                        "family": "trend_pullback",
                        "entry_timestamp": row["time"],
                        "entry_price": row["close"],
                        "side": "SHORT",
                        "stop_loss": row["close"] + sl,
                        "take_profit_full": row["close"] - 1.5 * sl,
                        "take_profit_partial": row["close"] - 1.0 * sl,
                        "partial_taken": False,
                        "ctx_bbp": bbp,
                        "ctx_rsi": rsi,
                        "ctx_adx": adx,
                        "ctx_trends": str(trends),
                    }

        # mean_revert_fade
        if active["mean_revert_fade"] is None and adx < 12:
            atr = row["pa.atr"]
            if bbp is not None and bbp > 1.05:
                active["mean_revert_fade"] = {
                    "family": "mean_revert_fade",
                    "entry_timestamp": row["time"],
                    "entry_price": row["close"],
                    "side": "SHORT",
                    "stop_loss": row["close"] + 0.8 * atr,
                    "take_profit_full": row["close"] - 1.2 * atr,
                    "take_profit_partial": row["close"] - 1.0 * atr,
                    "partial_taken": False,
                    "ctx_bbp": bbp,
                    "ctx_rsi": rsi,
                    "ctx_adx": adx,
                    "ctx_trends": str(trends),
                }
            elif bbp is not None and bbp < -0.05:
                active["mean_revert_fade"] = {
                    "family": "mean_revert_fade",
                    "entry_timestamp": row["time"],
                    "entry_price": row["close"],
                    "side": "LONG",
                    "stop_loss": row["close"] - 0.8 * atr,
                    "take_profit_full": row["close"] + 1.2 * atr,
                    "take_profit_partial": row["close"] + 1.0 * atr,
                    "partial_taken": False,
                    "ctx_bbp": bbp,
                    "ctx_rsi": rsi,
                    "ctx_adx": adx,
                    "ctx_trends": str(trends),
                }

        # momentum_breakout
        if active["momentum_breakout"] is None and adx > 18:
            atr = row["pa.atr"]
            if row["close"] > row.get("donch_high_48", np.nan):
                active["momentum_breakout"] = {
                    "family": "momentum_breakout",
                    "entry_timestamp": row["time"],
                    "entry_price": row["close"],
                    "side": "LONG",
                    "stop_loss": row["close"] - atr,
                    "take_profit_full": row["close"] + 1.5 * atr,
                    "take_profit_partial": row["close"] + 1.0 * atr,
                    "partial_taken": False,
                    "ctx_bbp": bbp,
                    "ctx_rsi": rsi,
                    "ctx_adx": adx,
                    "ctx_trends": str(trends),
                }
            elif row["close"] < row.get("donch_low_48", np.nan):
                active["momentum_breakout"] = {
                    "family": "momentum_breakout",
                    "entry_timestamp": row["time"],
                    "entry_price": row["close"],
                    "side": "SHORT",
                    "stop_loss": row["close"] + atr,
                    "take_profit_full": row["close"] - 1.5 * atr,
                    "take_profit_partial": row["close"] - 1.0 * atr,
                    "partial_taken": False,
                    "ctx_bbp": bbp,
                    "ctx_rsi": rsi,
                    "ctx_adx": adx,
                    "ctx_trends": str(trends),
                }

        # asia_range_breakout
        if active["asia_breakout"] is None and asia_high is not None and asia_low is not None and session in ["london", "ny"]:
            atr = row["pa.atr"]
            if row["close"] > asia_high:
                active["asia_breakout"] = {
                    "family": "asia_breakout",
                    "entry_timestamp": row["time"],
                    "entry_price": row["close"],
                    "side": "LONG",
                    "stop_loss": row["close"] - atr,
                    "take_profit_full": row["close"] + 1.5 * atr,
                    "take_profit_partial": row["close"] + 1.0 * atr,
                    "partial_taken": False,
                    "ctx_bbp": bbp,
                    "ctx_rsi": rsi,
                    "ctx_adx": adx,
                    "ctx_trends": str(trends),
                    "ctx_asia_high": asia_high,
                    "ctx_asia_low": asia_low,
                }
            elif row["close"] < asia_low:
                active["asia_breakout"] = {
                    "family": "asia_breakout",
                    "entry_timestamp": row["time"],
                    "entry_price": row["close"],
                    "side": "SHORT",
                    "stop_loss": row["close"] + atr,
                    "take_profit_full": row["close"] - 1.5 * atr,
                    "take_profit_partial": row["close"] - 1.0 * atr,
                    "partial_taken": False,
                    "ctx_bbp": bbp,
                    "ctx_rsi": rsi,
                    "ctx_adx": adx,
                    "ctx_trends": str(trends),
                    "ctx_asia_high": asia_high,
                    "ctx_asia_low": asia_low,
                }

    out_df = pd.DataFrame(trades)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out_df.to_parquet(args.output, index=False)
    wins = (out_df["outcome"] == 1).sum()
    losses = (out_df["outcome"] == -1).sum()
    win_rate = wins / len(out_df) if len(out_df) else 0
    print(f"Saved {len(out_df)} trades to {args.output}. Wins {wins} Losses {losses} WinRate {win_rate:.2%}")


if __name__ == "__main__":
    run()
