"""
Compute session and killzone labels for a feature parquet.
Adds columns: session (asia/london/ny), killzone (london_open, ny_open, asia, overlap, other)
"""
from __future__ import annotations
import pandas as pd
import argparse


def label_sessions(df: pd.DataFrame) -> pd.DataFrame:
    tz_df = df.copy()
    tz_df["dt"] = pd.to_datetime(tz_df["time"]).dt.tz_convert("UTC")
    tz_df["hour"] = tz_df["dt"].dt.hour

    def session_from_hour(h):
        if 0 <= h < 7:
            return "asia"
        if 7 <= h < 13:
            return "london"
        if 13 <= h < 21:
            return "ny"
        return "other"

    def killzone_from_hour(h):
        if 7 <= h < 9:
            return "london_open"
        if 13 <= h < 15:
            return "ny_open"
        if 0 <= h < 7:
            return "asia"
        if 9 <= h < 13:
            return "london"
        if 15 <= h < 21:
            return "ny"
        return "other"

    tz_df["session"] = tz_df["hour"].apply(session_from_hour)
    tz_df["killzone"] = tz_df["hour"].apply(killzone_from_hour)
    return tz_df


def main():
    ap = argparse.ArgumentParser(description="Add session/killzone columns to parquet.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    df = pd.read_parquet(args.input)
    df = df.sort_values("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize("UTC") if df["time"].dt.tz is None else pd.to_datetime(df["time"])
    out = label_sessions(df)
    out.to_parquet(args.output, index=False)
    print(f"Saved with session/killzone to {args.output}")


if __name__ == "__main__":
    main()
