from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import yaml


def _write_sample_ohlcv(csv_path: Path, start: datetime, bars: int = 120) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    price = 1900.0
    for idx in range(bars):
        ts = start + timedelta(minutes=idx)
        drift = (-1) ** idx * (5 + idx % 3)
        open_price = price
        close_price = price + drift * 0.5
        high = max(open_price, close_price) + 0.2
        low = min(open_price, close_price) - 0.2
        volume = 1000 + idx
        line = f"{ts:%Y-%m-%d} {ts:%H:%M} {open_price:.2f} {high:.2f} {low:.2f} {close_price:.2f} {volume:.2f}"
        lines.append(line)
        price = close_price
    csv_path.write_text("\n".join(lines), encoding="utf-8")


def test_make_brain_dataset_end_to_end(tmp_path: Path) -> None:
    data_root = tmp_path / "raw"
    symbol = "TESTBRAIN"
    timeframe = "1m"
    csv_path = data_root / symbol / f"{timeframe}.csv"
    _write_sample_ohlcv(csv_path, datetime(2024, 1, 1, 0, 0))

    output_parquet = tmp_path / "brain_dataset.parquet"
    sample_csv = tmp_path / "brain_dataset_sample.csv"

    config = {
        "symbol": symbol,
        "timeframes": [timeframe],
        "data_root": str(data_root),
        "strategies": [
            {
                "name": "rsi_mean_reversion",
                "params": {"rsi_oversold": 60, "rsi_overbought": 40},
            }
        ],
        "runs": [
            {
                "timeframe": timeframe,
                "start": "2024-01-01T00:00:00Z",
                "end": "2024-01-01T02:00:00Z",
                "phases": ["discovery"],
            }
        ],
        "output": {
            "parquet": str(output_parquet),
            "sample_csv": str(sample_csv),
        },
        "filters": {
            "min_rows": 1,
            "max_strategy_dominance": 1.0,
        },
    }

    config_path = tmp_path / "brain_dataset.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()
    subprocess.run(
        ["python", "-m", "scripts.make_brain_dataset", "--config", str(config_path)],
        check=True,
        env=env,
    )

    assert output_parquet.exists()
    assert sample_csv.exists()
    sample_df = pd.read_csv(sample_csv)
    required_cols = {
        "strategy_name",
        "r_multiple",
        "is_win",
        "feature_pa_rsi",
        "feature_ict_displacement_vs_atr",
        "feature_wyckoff_accumulation_phase",
        "feature_time_session",
    }
    missing = required_cols - set(sample_df.columns)
    assert not missing, f"Missing expected columns: {missing}"
    assert sample_df["r_multiple"].notna().all()
    assert sample_df["is_win"].isin([0, 1]).all()
