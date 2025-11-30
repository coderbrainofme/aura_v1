"""Evaluate Brain Advisor model robustness for GOLD."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml


def _parse_dt(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _load_yaml(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError("Evaluation config must be a mapping.")
    return data


def _load_dataset(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_parquet(path)
    except Exception:
        df = pd.read_pickle(path)
    df = df[df["symbol"] == "XAUUSD"].copy()
    df["timestamp_entry"] = pd.to_datetime(df["timestamp_entry"], utc=True)
    return df


def _load_model(path: Path) -> Dict[str, np.ndarray]:
    data = json.loads(path.read_text())
    model = {
        "weights": np.array(data["weights"], dtype=np.float64),
        "bias": float(data["bias"]),
        "mean": np.array(data["mean"], dtype=np.float64),
        "std": np.where(np.array(data["std"], dtype=np.float64) == 0, 1.0, np.array(data["std"], dtype=np.float64)),
        "features": list(data["features"]),
    }
    return model


def _predict(df: pd.DataFrame, model: Dict[str, np.ndarray]) -> np.ndarray:
    X = df[model["features"]].fillna(0).to_numpy(dtype=np.float64)
    X_std = (X - model["mean"]) / model["std"]
    logits = X_std @ model["weights"] + model["bias"]
    return 1.0 / (1.0 + np.exp(-logits))


def _metrics(probs: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    preds = (probs >= 0.5).astype(int)
    total = len(targets)
    accuracy = float((preds == targets).sum() / total) if total else 0.0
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
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": brier,
        "roc_auc": roc,
    }


def _bucket_stats(df: pd.DataFrame, probs: np.ndarray, top_pct: float = 0.2) -> Dict[str, float]:
    order = np.argsort(probs)
    n = len(df)
    top_n = max(1, int(n * top_pct))
    bottom_n = max(1, int(n * top_pct))
    top_idx = order[-top_n:]
    bottom_idx = order[:bottom_n]
    middle_mask = np.ones(n, dtype=bool)
    middle_mask[top_idx] = False
    middle_mask[bottom_idx] = False
    result = {}
    for label, idx in (
        ("top", top_idx),
        ("middle", np.where(middle_mask)[0]),
        ("bottom", bottom_idx),
    ):
        if len(idx) == 0:
            continue
        subset = df.iloc[idx]
        result[label] = {
            "winrate": float(subset["is_win"].mean()) if "is_win" in subset else 0.0,
            "avg_r_multiple": float(subset["r_multiple"].mean()) if "r_multiple" in subset else 0.0,
        }
    return result


def _time_segments(cfg_segments: List[Dict[str, str]], df: pd.DataFrame, probs: np.ndarray) -> Dict[str, Dict[str, float]]:
    outputs = {}
    for seg in cfg_segments:
        name = seg["name"]
        start = _parse_dt(seg["start"])
        end = _parse_dt(seg["end"])
        mask = (df["timestamp_entry"] >= start) & (df["timestamp_entry"] <= end)
        subset = df[mask]
        if subset.empty:
            outputs[name] = {"error": "no rows"}
            continue
        metrics = _metrics(probs[mask], subset["is_win"].to_numpy())
        metrics["buckets"] = _bucket_stats(subset, probs[mask])
        outputs[name] = metrics
    return outputs


def _strategy_metrics(df: pd.DataFrame, probs: np.ndarray, min_rows: int) -> Dict[str, Dict[str, float]]:
    outputs = {}
    for strategy, subset in df.groupby("strategy_name"):
        if len(subset) < min_rows:
            continue
        idx = subset.index
        metrics = _metrics(probs[idx], subset["is_win"].to_numpy())
        metrics["buckets"] = _bucket_stats(subset, probs[idx])
        outputs[strategy] = metrics
    return outputs


def _chaos_metrics(df: pd.DataFrame, probs: np.ndarray, chaos_field: str) -> Dict[str, Dict[str, float]]:
    if chaos_field not in df or df[chaos_field].isna().all():
        return {}
    outputs = {}
    for label, subset in df.groupby(chaos_field):
        idx = subset.index
        outputs[str(label)] = _metrics(probs[idx], subset["is_win"].to_numpy())
    return outputs


def _perturbation(df: pd.DataFrame, probs: np.ndarray, model: Dict[str, np.ndarray], noise_std: float, sample_size: int) -> Dict[str, float]:
    if len(df) == 0:
        return {}
    sample = df.sample(min(sample_size, len(df)), random_state=42)
    base = probs[sample.index]
    noisy_df = sample.copy()
    noise = np.random.normal(0.0, noise_std, size=(len(sample), len(model["features"])))
    noisy_df[model["features"]] = noisy_df[model["features"]].values + noise
    noisy_probs = _predict(noisy_df, model)
    diff = np.abs(noisy_probs - base)
    return {
        "mean_abs_change": float(diff.mean()),
        "max_abs_change": float(diff.max()),
    }


def _recommendation(strategy_metrics: Dict[str, Dict[str, float]]) -> Dict[str, str]:
    useful = [name for name, metrics in strategy_metrics.items() if metrics.get("roc_auc", 0) >= 0.55]
    weak = [name for name, metrics in strategy_metrics.items() if metrics.get("roc_auc", 0) < 0.55]
    if not useful:
        mode = "logging_only"
        note = "Brain not reliable; keep advisory-only logging."
    elif weak:
        mode = "selective"
        note = f"Use Brain for {', '.join(useful)}; skip {', '.join(weak)}."
    else:
        mode = "all_strategies"
        note = "Brain stable across strategies; safe to apply as size advisor."
    return {"mode": mode, "note": note}


def _write_report(json_path: Path, md_path: Path | None, payload: Dict[str, any]) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if md_path:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# Brain GOLD Evaluation", "", "## Overall Metrics", json.dumps(payload["overall"], indent=2), ""]
        lines.append("## Time Segments")
        for name, metrics in payload.get("time_segments", {}).items():
            lines.append(f"### {name}")
            lines.append(json.dumps(metrics, indent=2))
        lines.append("\n## Strategies")
        for name, metrics in payload.get("per_strategy", {}).items():
            lines.append(f"### {name}")
            lines.append(json.dumps(metrics, indent=2))
        lines.append("\n## Recommendation")
        lines.append(json.dumps(payload.get("recommendation", {}), indent=2))
        md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Brain Advisor robustness for GOLD")
    parser.add_argument("--config", required=True, help="YAML config path")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = _load_yaml(config_path)
    dataset_path = Path(cfg["dataset_path"])
    if not dataset_path.is_absolute():
        dataset_path = (config_path.parent / dataset_path).resolve()
    model_path = Path(cfg["model_path"])
    if not model_path.is_absolute():
        model_path = (config_path.parent / model_path).resolve()

    df = _load_dataset(dataset_path)
    model = _load_model(model_path)
    probs = _predict(df, model)
    y = df["is_win"].astype(int).to_numpy()

    overall = _metrics(probs, y)
    overall["buckets"] = _bucket_stats(df, probs)
    time_segments_cfg = cfg.get("time_segments", [])
    time_metrics = _time_segments(time_segments_cfg, df, probs)
    per_strategy = _strategy_metrics(df, probs, cfg.get("strategy_min_rows", 200))
    chaos_metrics = _chaos_metrics(df, probs, cfg.get("chaos_field", "chaos_variant"))
    perturb = _perturbation(
        df,
        probs,
        model,
        noise_std=cfg.get("perturbation", {}).get("noise_std", 0.01),
        sample_size=cfg.get("perturbation", {}).get("sample_size", 2000),
    )
    recommendation = _recommendation(per_strategy)

    output_cfg = cfg.get("output") or {}
    json_path = Path(output_cfg.get("json", "reports/brain_gold_eval.json"))
    md_path = output_cfg.get("md")
    md_path = Path(md_path) if md_path else None
    if json_path and not json_path.is_absolute():
        json_path = (config_path.parent / json_path).resolve()
    if md_path and not md_path.is_absolute():
        md_path = (config_path.parent / md_path).resolve()

    payload = {
        "overall": overall,
        "time_segments": time_metrics,
        "per_strategy": per_strategy,
        "chaos": chaos_metrics,
        "perturbation": perturb,
        "recommendation": recommendation,
    }
    _write_report(json_path, md_path, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
