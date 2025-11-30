"""
Capture context window for a single trade and render to PNG.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import mplfinance as mpf


def render_trade(chunk: pd.DataFrame, out_path: Path, title: str):
    chunk = chunk.copy()
    chunk.index = pd.to_datetime(chunk["time"])
    for col in ["open", "high", "low", "close"]:
        if col not in chunk.columns:
            raise ValueError(f"Missing column {col}")
    if "volume" not in chunk.columns:
        chunk["volume"] = 0
    mc = mpf.make_marketcolors(up="g", down="r", inherit=True)
    style = mpf.make_mpf_style(marketcolors=mc, gridstyle=":")
    addplots = []
    for col, color in [("BBL_20_2.0_2.0", "orange"), ("BBM_20_2.0_2.0", "yellow"), ("BBU_20_2.0_2.0", "orange")]:
        if col in chunk.columns:
            addplots.append(mpf.make_addplot(chunk[col], color=color, width=0.6))
    mpf.plot(chunk[["open", "high", "low", "close", "volume"]],
             type="candle", volume=True, addplot=addplots if addplots else None,
             style=style, savefig=str(out_path), title=title)


def capture_one(trade_log: str, features: str, idx: int, window: int, out_dir: str):
    trades = pd.read_parquet(trade_log)
    feats = pd.read_parquet(features).sort_values("time").reset_index(drop=True)
    feats["time"] = pd.to_datetime(feats["time"])
    trade = trades.loc[idx]
    entry_time = pd.to_datetime(trade["entry_timestamp"])
    feat_idx = feats.index[feats["time"] == entry_time]
    if len(feat_idx) == 0:
        print("Entry time not found in features.")
        return
    feat_idx = feat_idx[0]
    start = max(0, feat_idx - window)
    chunk = feats.iloc[start:feat_idx+1].copy()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"loser_{idx}.png"
    title = f"{trade['side']} loss @ {entry_time} | SL {trade.get('stop_loss', 0):.2f} TP {trade.get('take_profit_full', trade.get('take_profit', 0)):.2f}"
    render_trade(chunk, out_path, title)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Render a single trade context.")
    ap.add_argument("--trade-log", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--index", type=int, default=0, help="Index of trade in the log.")
    ap.add_argument("--window", type=int, default=200)
    ap.add_argument("--out-dir", default="images")
    args = ap.parse_args()
    capture_one(args.trade_log, args.features, args.index, args.window, args.out_dir)


if __name__ == "__main__":
    main()
