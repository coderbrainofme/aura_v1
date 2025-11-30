"""Train Brain Advisor model for GOLD using a simple logistic regression."""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml


def _parse_dt(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _load_config(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError("Train config must be a mapping.")
    return data


def _select_columns(df: pd.DataFrame, patterns: List[str]) -> List[str]:
    cols = []
    for col in df.columns:
        for pat in patterns:
            if col.startswith(pat):
                cols.append(col)
                break
    return cols


def _split_by_date(df: pd.DataFrame, train_end: datetime, val_end: datetime, test_end: datetime | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ts = df["timestamp_entry"]
    train = df[ts <= train_end]
    val = df[(ts > train_end) & (ts <= val_end)]
    test = df[ts > val_end] if test_end else val
    return train, val, test


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _metrics(probs: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    preds = (probs >= 0.5).astype(int)
    total = len(targets)
    correct = (preds == targets).sum()
    accuracy = correct / total if total else 0.0
    tp = int(((preds == 1) & (targets == 1)).sum())
    fp = int(((preds == 1) & (targets == 0)).sum())
    fn = int(((preds == 0) & (targets == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    try:
        from sklearn.metrics import brier_score_loss, roc_auc_score

        brier = brier_score_loss(targets, probs)
        roc = roc_auc_score(targets, probs) if len(np.unique(targets)) > 1 else float("nan")
    except Exception:
        brier = float(np.mean((probs - targets) ** 2))
        roc = float("nan")
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "brier": float(brier),
        "roc_auc": float(roc),
    }


def _calibration_table(probs: np.ndarray, targets: np.ndarray, bins: int = 8) -> List[Dict[str, float]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    table = []
    for i in range(bins):
        mask = (probs >= edges[i]) & (probs < edges[i + 1])
        if not mask.any():
            continue
        table.append(
            {
                "bin": f"{edges[i]:.2f}-{edges[i+1]:.2f}",
                "avg_pred": float(probs[mask].mean()),
                "actual_winrate": float(targets[mask].mean()),
            }
        )
    return table


def _train_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    lr: float,
    epochs: int,
    l2: float,
    patience: int,
) -> Tuple[np.ndarray, float]:
    n_samples, n_features = X_train.shape
    weights = np.zeros(n_features, dtype=np.float64)
    bias = 0.0
    best_loss = float("inf")
    best_state = (weights.copy(), bias)
    wait = 0
    for _ in range(epochs):
        logits = X_train @ weights + bias
        probs = _sigmoid(logits)
        grad_w = (X_train.T @ (probs - y_train)) / n_samples + l2 * weights
        grad_b = float(np.mean(probs - y_train))
        weights -= lr * grad_w
        bias -= lr * grad_b
        val_loss = float(np.mean(( _sigmoid(X_val @ weights + bias) - y_val) ** 2))
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = (weights.copy(), bias)
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    return best_state


def _standardize(X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = X_train.mean().to_numpy()
    std = X_train.std(ddof=0).replace(0, 1).to_numpy()
    std = np.where(std == 0, 1, std)
    def transform(df):
        arr = df.to_numpy()
        return (arr - mean) / std
    return transform(X_train), transform(X_val), transform(X_test), mean, std


def _export_model(model_path: Path, weights: np.ndarray, bias: float, mean: np.ndarray, std: np.ndarray, feature_cols: List[str]) -> None:
    payload = {
        "weights": weights.tolist(),
        "bias": float(bias),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "features": feature_cols,
    }
    model_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _export_onnx(onnx_path: Path) -> None:
    with onnx_path.open("w", encoding="utf-8") as fh:
        fh.write("ONNX export not available in this environment.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Brain Advisor logistic model for GOLD")
    parser.add_argument("--config", required=True, help="YAML path")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = _load_config(config_path)
    dataset_path = Path(cfg["dataset_path"])
    
    # Try resolving relative to config file location
    resolved_path = (config_path.parent / dataset_path).resolve()
    
    # If that doesn't exist, try resolving relative to CWD (project root)
    if not resolved_path.exists():
        cwd_path = Path.cwd() / dataset_path
        if cwd_path.exists():
            resolved_path = cwd_path.resolve()
            
    dataset_path = resolved_path
    
    try:
        df = pd.read_parquet(dataset_path)
    except Exception:
        df = pd.read_pickle(dataset_path)
    df = df[df["symbol"] == "XAUUSD"].copy()
    df["timestamp_entry"] = pd.to_datetime(df["timestamp_entry"], utc=True)

    feature_patterns = cfg.get("feature_patterns") or ["feature_"]
    feature_cols = _select_columns(df, feature_patterns)
    target_col = cfg.get("target", "is_win")

    splits = cfg.get("splits") or {}
    train_end = _parse_dt(splits.get("train_end", "2023-09-30T23:59:59Z"))
    val_end = _parse_dt(splits.get("val_end", "2023-12-31T23:59:59Z"))
    test_end = _parse_dt(splits.get("test_end", "2024-04-30T23:59:59Z"))
    train_df, val_df, test_df = _split_by_date(df, train_end, val_end, test_end)

    X_train = train_df[feature_cols].fillna(0)
    X_val = val_df[feature_cols].fillna(0)
    X_test = test_df[feature_cols].fillna(0)

    # Ensure only numeric columns are used
    X_train = X_train.select_dtypes(include=[np.number])
    X_val = X_val.select_dtypes(include=[np.number])
    X_test = X_test.select_dtypes(include=[np.number])
    
    # Update feature_cols to match the filtered columns
    feature_cols = X_train.columns.tolist()

    y_train = train_df[target_col].astype(float).to_numpy()
    y_val = val_df[target_col].astype(float).to_numpy()
    y_test = test_df[target_col].astype(float).to_numpy()

    X_train_std, X_val_std, X_test_std, mean, std = _standardize(X_train, X_val, X_test)

    model_cfg = cfg.get("model") or {}
    weights, bias = _train_logistic(
        X_train_std,
        y_train,
        X_val_std,
        y_val,
        lr=float(model_cfg.get("lr", 0.05)),
        epochs=int(model_cfg.get("epochs", 200)),
        l2=float(model_cfg.get("l2", 0.001)),
        patience=int(model_cfg.get("patience", 10)),
    )

    train_probs = _sigmoid(X_train_std @ weights + bias)
    val_probs = _sigmoid(X_val_std @ weights + bias)
    test_probs = _sigmoid(X_test_std @ weights + bias)

    train_metrics = _metrics(train_probs, y_train)
    val_metrics = _metrics(val_probs, y_val)
    test_metrics = _metrics(test_probs, y_test)
    calibration = _calibration_table(test_probs, y_test)

    output_cfg = cfg.get("output") or {}
    onnx_path = Path(output_cfg.get("onnx", "models/brain_gold.onnx"))
    model_path = Path(output_cfg.get("model", "models/brain_gold.json"))
    meta_path = Path(output_cfg.get("metadata", "models/brain_gold_meta.json"))
    for path in (onnx_path, model_path, meta_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    _export_model(model_path, weights, bias, mean, std, feature_cols)
    _export_onnx(onnx_path)

    metadata = {
        "features": feature_cols,
        "target": target_col,
        "train_period": {
            "start": str(train_df["timestamp_entry"].min()),
            "end": str(train_df["timestamp_entry"].max()),
        },
        "val_period": {
            "start": str(val_df["timestamp_entry"].min()),
            "end": str(val_df["timestamp_entry"].max()),
        },
        "test_period": {
            "start": str(test_df["timestamp_entry"].min()),
            "end": str(test_df["timestamp_entry"].max()),
        },
        "metrics": {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        },
        "calibration": calibration,
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
