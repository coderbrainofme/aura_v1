"""
Build a visual embedding + tag index over historical features for XAUUSD.

This pulls a sliding window over the feature parquet, renders multi-view charts,
extracts CNN embeddings + pattern tags, and writes a parquet ready for FAISS/Annoy.
"""

import argparse
import os
import pandas as pd
import numpy as np
import tensorflow as tf
from aura.engines.visual_cnn import VisualCNNEngine


def build_visual_index(
    features_path: str,
    output_path: str,
    window: int = 64,
    stride: int = 4,
    max_windows: int = None,
    timeframe_prefix: str | None = None,
    device: str = "CPU:0",
) -> None:
    df = pd.read_parquet(features_path)
    df = df.sort_values("time").reset_index(drop=True)

    vcnn = VisualCNNEngine(allow_dummy=not bool(os.getenv("AURA_CNN_MODEL_PATH")))
    execution_device = "/CPU:0" if device.upper().startswith("CPU") else device
    records = []
    embeddings = []

    total = max(0, len(df) - window + 1)
    if total == 0:
        print("No windows available; aborting.")
        return

    processed = 0
    for start in range(0, len(df) - window + 1, stride):
        if max_windows is not None and processed >= max_windows:
            break
        chunk = df.iloc[start : start + window].copy()
        chunk.index = pd.to_datetime(chunk["time"])

        # If timeframe_prefix provided (e.g., "4h_"), pick and strip that prefix.
        if timeframe_prefix:
            cols_map = {}
            for base in ["open", "high", "low", "close", "volume", "BBL_20_2.0_2.0", "BBM_20_2.0_2.0", "BBU_20_2.0_2.0", "BBP_20_2.0_2.0", "ict.bullish_fvg_mitigated", "ict.bearish_fvg_mitigated"]:
                prefixed = f"{timeframe_prefix}{base}"
                if prefixed in chunk.columns:
                    cols_map[prefixed] = base
            if not cols_map:
                print(f"No columns found for prefix {timeframe_prefix}; aborting.")
                return
            chunk = chunk[list(cols_map.keys())].rename(columns=cols_map)
        else:
            cols = ["open", "high", "low", "close", "volume"]
            for extra in ["BBL_20_2.0_2.0", "BBM_20_2.0_2.0", "BBU_20_2.0_2.0", "BBP_20_2.0_2.0", "ict.bullish_fvg_mitigated", "ict.bearish_fvg_mitigated"]:
                if extra in chunk.columns:
                    cols.append(extra)
            chunk = chunk[cols]

        with tf.device(execution_device):
            embedding, tags, image_id, image_path = vcnn.process_ohlcv_data(chunk)
        embeddings.append(embedding)
        records.append(
            {
                "start_time": chunk.index[0],
                "end_time": chunk.index[-1],
                "start_idx": start,
                "end_idx": start + window,
                "image_id": image_id,
                "pattern_tags": tags,
                "image_path": image_path,
            }
        )

        if len(records) % 250 == 0:
            print(f"Processed {len(records)} windows / ~{total} ...")
        processed += 1

    meta_df = pd.DataFrame(records)
    embed_df = pd.DataFrame(embeddings, columns=[f"embed_{i}" for i in range(len(embeddings[0]))])
    out_df = pd.concat([meta_df, embed_df], axis=1)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out_df.to_parquet(output_path, index=False)
    print(f"Saved visual index with {len(out_df)} rows to {output_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Build visual embedding index for Aura.")
    p.add_argument("--features", default="data/processed/XAUUSD/4h_validation_features.parquet", help="Parquet with OHLCV + overlays.")
    p.add_argument("--output", default="data/processed/XAUUSD/visual_index_v1.parquet", help="Where to save the embedding index.")
    p.add_argument("--window", type=int, default=64, help="Number of bars per window.")
    p.add_argument("--stride", type=int, default=4, help="Stride between windows.")
    p.add_argument("--max-windows", type=int, default=None, help="Optional cap on number of windows (for quick runs).")
    p.add_argument("--timeframe-prefix", type=str, default=None, help="Prefix (e.g., '4h_') to select columns from unified dataset.")
    p.add_argument("--device", type=str, default="CPU:0", help="TensorFlow device string, e.g., 'CPU:0'.")
    return p.parse_args()


def main():
    args = parse_args()
    build_visual_index(
        args.features,
        args.output,
        window=args.window,
        stride=args.stride,
        max_windows=args.max_windows,
        timeframe_prefix=args.timeframe_prefix,
        device=args.device,
    )


if __name__ == "__main__":
    main()
