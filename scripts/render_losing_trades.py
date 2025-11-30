"""
Render losing trades with context windows and propose simple alternative scenarios.

Usage:
  python scripts/render_losing_trades.py \
    --trade-log data/processed/XAUUSD/pass2_5m_soft_trade_log.parquet \
    --features data/processed/XAUUSD/5m_features.parquet \
    --limit 10 --window 200
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import List
import pandas as pd
import mplfinance as mpf


def render_trade(chunk: pd.DataFrame, out_path: Path, title: str):
    chunk = chunk.copy()
    chunk.index = pd.to_datetime(chunk["time"])
    # Ensure required columns
    for col in ["open", "high", "low", "close"]:
        if col not in chunk.columns:
            raise ValueError(f"Missing column {col}")
    if "volume" not in chunk.columns:
        # Try prefixed volume
        vol_cols = [c for c in chunk.columns if c.endswith("volume")]
        if vol_cols:
            chunk["volume"] = chunk[vol_cols[0]]
        else:
            chunk["volume"] = 0
    mc = mpf.make_marketcolors(up="g", down="r", inherit=True)
    style = mpf.make_mpf_style(marketcolors=mc, gridstyle=":")
    addplots = []
    for col, color in [("BBL_20_2.0_2.0", "orange"), ("BBM_20_2.0_2.0", "yellow"), ("BBU_20_2.0_2.0", "orange")]:
        if col in chunk.columns:
            addplots.append(mpf.make_addplot(chunk[col], color=color, width=0.6))
    fname = out_path
    mpf.plot(
        chunk[["open", "high", "low", "close", "volume"]],
        type="candle",
        volume=True,
        addplot=addplots if addplots else None,
        style=style,
        savefig=str(fname),
        title=title,
    )


def main():
    ap = argparse.ArgumentParser(description="Render losing trades with context windows.")
    ap.add_argument("--trade-log", required=True, help="Parquet with trade log.")
    ap.add_argument("--features", required=True, help="Parquet with features.")
    ap.add_argument("--limit", type=int, default=10, help="Max losing trades to render.")
    ap.add_argument("--window", type=int, default=200, help="Number of bars prior to entry to include.")
    ap.add_argument("--output-dir", default="logs/loser_renders", help="Directory to write PNGs + CSV.")
    args = ap.parse_args()

    trades = pd.read_parquet(args.trade_log)
    feats = pd.read_parquet(args.features)
    feats["time"] = pd.to_datetime(feats["time"])
    feats = feats.sort_values("time").reset_index(drop=True)

    losers = trades[trades["outcome"] == -1].copy()
    if losers.empty:
        print("No losing trades found.")
        return
    losers = losers.sort_values("entry_timestamp").head(args.limit)

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    for i, row in losers.iterrows():
        entry_time = pd.to_datetime(row["entry_timestamp"])
        idx = feats.index[feats["time"] == entry_time]
        if len(idx) == 0:
            continue
        idx = idx[0]
        start = max(0, idx - args.window)
        chunk = feats.iloc[start : idx + 1].copy()
        fname = outdir / f"loser_{i}.png"
        title = f"{row['side']} loss @ {entry_time} | SL {row['stop_loss']:.2f} TP {row['take_profit_full'] if 'take_profit_full' in row else row.get('take_profit', 0):.2f}"
        try:
            render_trade(chunk, fname, title)
        except Exception as e:
            print(f"Render failed for trade {i}: {e}")
            continue
        rows.append(
            {
                "entry_time": entry_time,
                "side": row["side"],
                "entry_price": row["entry_price"],
                "stop_loss": row.get("stop_loss"),
                "take_profit": row.get("take_profit_full", row.get("take_profit")),
                "reason": row.get("reason"),
                "image": str(fname),
            }
        )

    if rows:
        pd.DataFrame(rows).to_csv(outdir / "loser_render_index.csv", index=False)
        print(f"Rendered {len(rows)} losing trades to {outdir}")
    else:
        print("No trades rendered.")


if __name__ == "__main__":
    main()
