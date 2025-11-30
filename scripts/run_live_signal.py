"""
Fetch live data (TwelveData), compute quick MTF context, and emit a probe signal.

Usage:
PYTHONPATH=. AURA_NOTIFY_TELEGRAM=1 python scripts/run_live_signal.py --symbol XAU/USD --base-interval 1h

Notes:
- Uses TwelveData API key from TWELVEDATA_API_KEY.
- Requires AURA_CNN_MODEL_PATH (Torch .pt/.pth exported via scripts/train_cnn.py).
- Telegram summary if AURA_NOTIFY_TELEGRAM=1 (uses TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID).
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from aura.data.twelvedata_client import TwelveDataClient
from aura.engines.telegram_notifier import TelegramNotifier
from aura.engines.visual_cnn import VisualCNNEngine


def fetch_interval(client: TwelveDataClient, symbol: str, interval: str, size: int) -> pd.DataFrame:
    for attempt in (size, 200, 120, 60):
        df = client.fetch_ohlcv(symbol=symbol, interval=interval, outputsize=attempt)
        if not df.empty:
            df = df.sort_values("time").reset_index(drop=True)
            return df
    raise RuntimeError(f"No data returned for {symbol} {interval}")


def resample_from_base(base: pd.DataFrame, interval: str) -> pd.DataFrame:
    freq = interval.upper()
    tmp = base.copy()
    tmp["time"] = pd.to_datetime(tmp["time"])
    tmp = tmp.set_index("time")
    agg = tmp.resample(freq).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    agg = agg.dropna().reset_index()
    if agg.empty:
        raise RuntimeError(f"Cannot resample base data to {interval}")
    return agg


def compute_trend(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> Dict[str, float | str]:
    df = df.copy()
    df["sma_fast"] = df["close"].rolling(fast).mean()
    df["sma_slow"] = df["close"].rolling(slow).mean()
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else latest
    trend = "UP" if latest["sma_fast"] > latest["sma_slow"] else "DOWN"
    cross = None
    if prev["sma_fast"] <= prev["sma_slow"] and latest["sma_fast"] > latest["sma_slow"]:
        cross = "BULL_CROSS"
    elif prev["sma_fast"] >= prev["sma_slow"] and latest["sma_fast"] < latest["sma_slow"]:
        cross = "BEAR_CROSS"
    return {
        "trend": trend,
        "cross": cross,
        "sma_fast": float(latest["sma_fast"]),
        "sma_slow": float(latest["sma_slow"]),
        "close": float(latest["close"]),
        "timestamp": latest["time"],
    }


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift()).abs(),
            (df["low"] - df["close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return float(tr.ewm(span=period, adjust=False).mean().iloc[-1])


def build_message(symbol: str, dir_bias: str, entry: float, stop: float, tp: float, ctx: Dict[str, str | float]) -> str:
    return (
        f"{symbol} probe signal\\n"
        f"Bias: {dir_bias}\\n"
        f"Entry: {entry:.2f}\\n"
        f"Stop: {stop:.2f}\\n"
        f"TP: {tp:.2f}\\n"
        f"Context: {ctx.get('context_text','')}\\n"
        f"Notes: {ctx.get('notes','')}"
    )


def maybe_notify(msg: str) -> None:
    if os.getenv("AURA_NOTIFY_TELEGRAM") != "1":
        return
    try:
        notifier = TelegramNotifier()
        notifier.send_message(msg)
        print("Telegram sent.")
    except Exception as exc:
        print(f"Telegram send failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live MTF signal generator (rules-based probe).")
    parser.add_argument("--symbol", default="XAU/USD")
    parser.add_argument("--base-interval", default="1h", help="Base interval for ATR and entries (e.g., 1h)")
    parser.add_argument("--htf-interval", default="4h", help="Higher timeframe for alignment (e.g., 4h)")
    parser.add_argument("--l1-interval", default="15m", help="Lower timeframe for trigger/cross if available")
    args = parser.parse_args()

    client = TwelveDataClient()
    symbol = args.symbol
    cnn = VisualCNNEngine(model_path=os.getenv("AURA_CNN_MODEL_PATH"))

    # Fetch base first (used for fallback resampling)
    base = fetch_interval(client, symbol, args.base_interval, size=300)
    try:
        htf = fetch_interval(client, symbol, args.htf_interval, size=200)
    except RuntimeError:
        print(f"Falling back to resampling base data for {args.htf_interval}.")
        htf = resample_from_base(base, args.htf_interval)
    try:
        ltf = fetch_interval(client, symbol, args.l1_interval, size=300)
    except Exception:
        ltf = pd.DataFrame()

    # Trends
    htf_ctx = compute_trend(htf)
    base_ctx = compute_trend(base)

    # ATR for sizing/levels
    atr = compute_atr(base)
    last_close = base_ctx["close"]

    # Lower TF trigger
    ltf_cross = None
    if not ltf.empty:
        ltf_cross = compute_trend(ltf)["cross"]

    # Direction
    dir_bias = None
    if htf_ctx["trend"] == base_ctx["trend"]:
        dir_bias = "LONG" if base_ctx["trend"] == "UP" else "SHORT"

    entry = stop = tp = None
    if dir_bias == "LONG":
        entry = last_close + 0.25 * atr
        stop = last_close - 0.9 * atr
        tp = last_close + 1.5 * atr
    elif dir_bias == "SHORT":
        entry = last_close - 0.25 * atr
        stop = last_close + 0.9 * atr
        tp = last_close - 1.5 * atr

    notes = []
    if ltf_cross:
        notes.append(f"LTF cross: {ltf_cross}")
    if dir_bias is None:
        notes.append("HTF/Base not aligned — stand aside.")

    ctx_text = (
        f"{args.htf_interval} trend {htf_ctx['trend']} (SMA20 {htf_ctx['sma_fast']:.2f} vs SMA50 {htf_ctx['sma_slow']:.2f}); "
        f"{args.base_interval} trend {base_ctx['trend']} close {last_close:.2f} ATR14 {atr:.2f}"
    )

    # Optional CNN context on last N base bars
    try:
        _, pattern_tag, _, _ = cnn.process_ohlcv_data(base.tail(60)[["open", "high", "low", "close"]])
        notes.append(f"CNN tag: {pattern_tag}")
    except Exception:
        pass

    msg = build_message(
        symbol,
        dir_bias or "NO_TRADE",
        entry or last_close,
        stop or last_close,
        tp or last_close,
        {"context_text": ctx_text, "notes": "; ".join(notes) or "Rule-based probe + CNN context."},
    )
    print(msg)
    maybe_notify(msg)


if __name__ == "__main__":
    main()
