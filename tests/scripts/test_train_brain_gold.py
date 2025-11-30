from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def _build_dataset(path: Path, rows: int = 60) -> None:
    start = datetime(2023, 1, 1)
    data = []
    for i in range(rows):
        ts = start + timedelta(days=i)
        data.append(
            {
                "symbol": "XAUUSD",
                "timestamp_entry": ts,
                "timestamp_exit": ts + timedelta(days=1),
                "feature_pa_rsi": 30 + np.sin(i / 5) * 10,
                "feature_pa_atr": 1 + np.cos(i / 4) * 0.1,
                "feature_ict_displacement_vs_atr": abs(np.sin(i / 7)),
                "feature_wyckoff_accumulation_phase": float(i % 2 == 0),
                "feature_time_session": "LONDON",
                "strategy_name": "rsi_mean_reversion",
                "pnl": float(np.random.randn()),
                "r_multiple": float(np.random.randn()),
                "is_win": int(i % 2 == 0),
            }
        )
    df = pd.DataFrame(data)
    df.to_pickle(path)


def test_train_brain_gold(tmp_path: Path) -> None:
    dataset_path = tmp_path / "gold_dataset.parquet"
    _build_dataset(dataset_path)
    onnx_path = tmp_path / "brain_gold.onnx"
    model_path = tmp_path / "brain_gold.joblib"
    meta_path = tmp_path / "brain_gold_meta.json"

    config = {
        "dataset_path": str(dataset_path),
        "target": "is_win",
        "feature_patterns": ["feature_pa_", "feature_ict_", "feature_wyckoff_"],
        "splits": {
            "train_end": "2023-02-15T00:00:00Z",
            "val_end": "2023-03-15T00:00:00Z",
            "test_end": "2023-04-15T00:00:00Z",
        },
        "model": {
            "type": "logreg",
            "C": 0.5,
            "max_iter": 200,
        },
        "output": {
            "onnx": str(onnx_path),
            "model": str(model_path),
            "metadata": str(meta_path),
        },
    }
    config_path = tmp_path / "brain_train.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()
    subprocess.run(
        ["python", "-m", "scripts.train_brain_gold", "--config", str(config_path)],
        env=env,
        check=True,
    )

    assert onnx_path.exists()
    assert model_path.exists()
    assert meta_path.exists()
    metadata = json.loads(meta_path.read_text())
    assert "features" in metadata and metadata["features"], "Metadata missing features"
    assert "metrics" in metadata and "test" in metadata["metrics"], "Metadata missing metrics"
