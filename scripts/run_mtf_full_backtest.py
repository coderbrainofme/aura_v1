"""
Full historical MTF backtest on 5m base with HTF influence (1h/4h/1d).

Logic:
- Base signal: 5m SMA(10/30) crossover
- Trend alignment: require majority agreement of 1h/4h/1d trends with signal
- Filters: skip opposing mitigated FVGs, skip if BBP extreme (>1.05 long, < -0.05 short), require ADX > 12
- Exits: SL = 1*ATR, partial at 1R (move to BE), full TP at 1.5R
- Logs full trade context (including losers) to parquet
"""
from __future__ import annotations
import pandas as pd
import numpy as np
import os

def load_tf(path: str, cols_prefix: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.sort_values("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"])
    df = df.add_prefix(cols_prefix)
    df = df.rename(columns={f"{cols_prefix}time": "time"})
    return df


def trend_align(signal_side: str, trends: list[str]) -> bool:
    ups = trends.count("UPTREND")
    downs = trends.count("DOWNTREND")
    if signal_side == "LONG":
        return ups >= downs
    else:
        return downs >= ups


def run_backtest():
    base = pd.read_parquet("data/processed/XAUUSD/5m_features.parquet").sort_values("time").reset_index(drop=True)
    base["time"] = pd.to_datetime(base["time"])

    h1 = load_tf("data/processed/XAUUSD/1h_features.parquet", "h1_")
    h4 = load_tf("data/processed/XAUUSD/4h_features.parquet", "h4_")
    d1 = load_tf("data/processed/XAUUSD/1d_features.parquet", "d1_")

    df = pd.merge_asof(base, h1, on="time", direction="backward")
    df = pd.merge_asof(df, h4, on="time", direction="backward")
    df = pd.merge_asof(df, d1, on="time", direction="backward")

    df["sma_short"] = df["close"].rolling(10).mean()
    df["sma_long"] = df["close"].rolling(30).mean()
    df["sma_short_prev"] = df["sma_short"].shift(1)
    df["sma_long_prev"] = df["sma_long"].shift(1)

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
        if pd.isna(row["sma_long"]) or pd.isna(row.get("pa.atr", np.nan)):
            continue

        bull = row["sma_short"] > row["sma_long"] and row["sma_short_prev"] <= row["sma_long_prev"]
        bear = row["sma_short"] < row["sma_long"] and row["sma_short_prev"] >= row["sma_long_prev"]
        side = None
        if bull:
            # Trend alignment
            trends = [row.get("h1_market.regime.trend"), row.get("h4_market.regime.trend"), row.get("d1_market.regime.trend")]
            if not trend_align("LONG", [t for t in trends if pd.notna(t)]):
                pass
            elif row.get("ict.bearish_fvg_mitigated", False):
                pass
            elif row.get("BBP_20_2.0_2.0") is not None and row["BBP_20_2.0_2.0"] > 1.05:
                pass
            elif row.get("pa.adx", 0) < 12:
                pass
            else:
                side = "LONG"
        elif bear:
            trends = [row.get("h1_market.regime.trend"), row.get("h4_market.regime.trend"), row.get("d1_market.regime.trend")]
            if not trend_align("SHORT", [t for t in trends if pd.notna(t)]):
                pass
            elif row.get("ict.bullish_fvg_mitigated", False):
                pass
            elif row.get("BBP_20_2.0_2.0") is not None and row["BBP_20_2.0_2.0"] < -0.05:
                pass
            elif row.get("pa.adx", 0) < 12:
                pass
            else:
                side = "SHORT"

        if side:
            atr = row["pa.atr"]
            sl = 1.0 * atr
            tp_full = 1.5 * atr
            tp_partial = 1.0 * atr
            active = {
                "entry_timestamp": row["time"],
                "entry_price": row["close"],
                "side": side,
                "stop_loss": row["close"] - sl if side == "LONG" else row["close"] + sl,
                "take_profit_full": row["close"] + tp_full if side == "LONG" else row["close"] - tp_full,
                "take_profit_partial": row["close"] + tp_partial if side == "LONG" else row["close"] - tp_partial,
                "partial_taken": False,
                "reason": "MTF SMA + trend + BBP/FVG/ADX",
                # Context logging
                "ctx_bbp": row.get("BBP_20_2.0_2.0"),
                "ctx_rsi": row.get("pa.rsi"),
                "ctx_adx": row.get("pa.adx"),
                "ctx_bull_fvg": row.get("ict.bullish_fvg_mitigated"),
                "ctx_bear_fvg": row.get("ict.bearish_fvg_mitigated"),
                "ctx_h1_trend": row.get("h1_market.regime.trend"),
                "ctx_h4_trend": row.get("h4_market.regime.trend"),
                "ctx_d1_trend": row.get("d1_market.regime.trend"),
            }

    print(f"Completed trades: {len(trades)}")
    if not trades:
        return
    out_df = pd.DataFrame(trades)
    os.makedirs("data/processed/XAUUSD", exist_ok=True)
    out_df.to_parquet(output_dir := "data/processed/XAUUSD/mtf_5m_trade_log.parquet", index=False)
    wins = (out_df["outcome"] == 1).sum()
    losses = (out_df["outcome"] == -1).sum()
    print(f"Saved {len(trades)} trades to {output_dir}. Wins {wins} Losses {losses} WinRate {wins/len(trades):.2%}")


if __name__ == "__main__":
    run_backtest()
