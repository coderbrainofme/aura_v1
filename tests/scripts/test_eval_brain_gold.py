from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def _build_dataset(path: Path, rows: int = 120) -> None:
    start = datetime(2022, 1, 1)
    data = []
    for i in range(rows):
        ts = start + timedelta(days=i)
        data.append(
            {
                "symbol": "XAUUSD",
                "timestamp_entry": ts,
                "timestamp_exit": ts + timedelta(days=1),
                "feature_pa_rsi": 30 + np.sin(i / 5) * 5,
                "feature_pa_atr": 1 + np.cos(i / 7) * 0.1,
                "feature_ict_displacement_vs_atr": abs(np.sin(i / 4)),
                "feature_wyckoff_accumulation_phase": float(i % 2 == 0),
                "strategy_name": "rsi" if i % 3 else "ict",
                "r_multiple": float(np.random.randn()),
                "is_win": int(i % 2 == 0),
                "chaos_variant": i % 2,
            }
        )
    pd.DataFrame(data).to_pickle(path)


def _build_model(path: Path, features: list[str]) -> None:
    weights = np.ones(len(features)).tolist()
    bias = 0.0
    mean = [0.0] * len(features)
    std = [1.0] * len(features)
    payload = {
        "weights": weights,
        "bias": bias,
        "mean": mean,
        "std": std,
        "features": features,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_eval_brain_gold(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.pkl"
    _build_dataset(dataset_path)
    model_path = tmp_path / "model.json"
    feature_cols = ["feature_pa_rsi", "feature_pa_atr", "feature_ict_displacement_vs_atr", "feature_wyckoff_accumulation_phase"]
    _build_model(model_path, feature_cols)

    report_json = tmp_path / "brain_eval.json"
    report_md = tmp_path / "brain_eval.md"

    config = {
        "dataset_path": str(dataset_path),
        "model_path": str(model_path),
        "time_segments": [
            {"name": "early", "start": "2022-01-01T00:00:00Z", "end": "2022-02-28T23:59:59Z"},
            {"name": "mid", "start": "2022-03-01T00:00:00Z", "end": "2022-04-30T23:59:59Z"},
        ],
        "strategy_min_rows": 10,
        "chaos_field": "chaos_variant",
        "perturbation": {"noise_std": 0.01, "sample_size": 50},
        "output": {
            "json": str(report_json),
            "md": str(report_md),
        },
    }
    config_path = tmp_path / "eval.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()
    subprocess.run(
        ["python", "-m", "scripts.eval_brain_gold", "--config", str(config_path)],
        env=env,
        check=True,
    )

    assert report_json.exists()
    payload = json.loads(report_json.read_text())
    assert "overall" in payload and "metrics" not in payload["overall"]
    assert "time_segments" in payload and payload["time_segments"], "Missing time segment metrics"
    assert report_md.exists()
