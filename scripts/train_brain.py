"""Train a simple Brain Advisor classifier on the prepared dataset."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def split_by_date(df: pd.DataFrame, train_end: datetime, val_end: datetime, test_end: datetime | None = None):
    ts = df["timestamp_entry"]
    train_mask = ts < train_end
    val_mask = (ts >= train_end) & (ts < val_end)
    if test_end:
        test_mask = ts >= val_end
    else:
        test_mask = ts >= val_end
    return df[train_mask], df[val_mask], df[test_mask]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Brain Advisor model using HistGradientBoosting.")
    parser.add_argument("--dataset", required=True, help="CSV/Parquet dataset path")
    parser.add_argument("--train-end", required=True, help="ISO datetime for end of training window")
    parser.add_argument("--val-end", required=True, help="ISO datetime for end of validation window")
    parser.add_argument("--model-output", default="models/brain_advisor.joblib")
    parser.add_argument("--metadata-output", default="models/brain_advisor_meta.json")
    args = parser.parse_args()

    data_path = Path(args.dataset)
    if data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path, parse_dates=["timestamp_entry", "timestamp_exit"], infer_datetime_format=True)

    if df.empty:
        raise SystemExit("Dataset is empty; cannot train Brain Advisor.")

    train_end = parse_dt(args.train_end)
    val_end = parse_dt(args.val_end)
    train_df, val_df, test_df = split_by_date(df, train_end, val_end)

    def select_features(frame: pd.DataFrame):
        cols = [c for c in frame.columns if c.startswith("feat__")]
        extra_num = [
            "holding_minutes",
            "portfolio_equity",
            "portfolio_drawdown_pct",
            "open_positions",
            "guardian_consecutive_losses",
            "guardian_size_multiplier",
            "signal_confidence",
            "r_multiple",
        ]
        extra_cat = ["strategy_name", "side", "signal_reason", "guardian_state", "dataset_split"]
        numeric_cols = [c for c in extra_num if c in frame.columns] + [c for c in cols if frame[c].dtype != "object"]
        categorical_cols = [c for c in extra_cat if c in frame.columns]
        categorical_cols += [c for c in cols if frame[c].dtype == "object"]
        return numeric_cols, categorical_cols, cols

    numeric_cols, categorical_cols, feature_cols = select_features(df)
    feature_columns = list(dict.fromkeys(numeric_cols + categorical_cols))

    X_train = train_df[feature_columns]
    y_train = train_df["win_flag"].astype(int)
    X_val = val_df[feature_columns]
    y_val = val_df["win_flag"].astype(int)
    X_test = test_df[feature_columns]
    y_test = test_df["win_flag"].astype(int)

    numeric_transformer = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )
    model = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=300,
        l2_regularization=0.01,
    )
    clf = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    clf.fit(X_train, y_train)

    def evaluate(frame, labels, split_name: str):
        if frame.empty:
            return {"split": split_name, "roc_auc": None, "brier": None}
        proba = clf.predict_proba(frame)[:, 1]
        roc_auc = roc_auc_score(labels, proba) if len(np.unique(labels)) > 1 else None
        brier = brier_score_loss(labels, proba)
        return {"split": split_name, "roc_auc": roc_auc, "brier": brier}

    metrics = [
        evaluate(X_train, y_train, "train"),
        evaluate(X_val, y_val, "val"),
        evaluate(X_test, y_test, "test"),
    ]

    Path(args.model_output).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, args.model_output)
    metadata = {
        "feature_columns": feature_columns,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "all_columns": feature_columns,
        "train_end": args.train_end,
        "val_end": args.val_end,
        "metrics": metrics,
    }
    with open(args.metadata_output, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    metrics_path = Path(args.metadata_output).with_suffix(".metrics.json")
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"Brain model saved to {args.model_output}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
