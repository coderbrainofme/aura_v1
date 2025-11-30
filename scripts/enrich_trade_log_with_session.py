"""
Enrich trade log with session/killzone info by merging from feature parquet.
"""
from __future__ import annotations
import argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Enrich trade log with session/killzone.")
    ap.add_argument("--trade-log", required=True)
    ap.add_argument("--features", required=True, help="Feature parquet with session/killzone columns.")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    trades = pd.read_parquet(args.trade_log)
    feats = pd.read_parquet(args.features)[["time", "session", "killzone"]] if "session" in pd.read_parquet(args.features).columns else pd.DataFrame()
    if feats.empty:
        print("Features missing session/killzone columns; nothing to enrich.")
        trades.to_parquet(args.output, index=False)
        return
    feats["time"] = pd.to_datetime(feats["time"])
    trades["entry_timestamp"] = pd.to_datetime(trades["entry_timestamp"])
    enriched = pd.merge_asof(trades.sort_values("entry_timestamp"), feats.sort_values("time"),
                             left_on="entry_timestamp", right_on="time", direction="backward")
    enriched = enriched.drop(columns=["time"])
    enriched.to_parquet(args.output, index=False)
    print(f"Saved enriched trade log to {args.output}")


if __name__ == "__main__":
    main()
