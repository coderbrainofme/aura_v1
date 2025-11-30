"""Inference helper for the Brain Advisor model."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable

import joblib
import pandas as pd
import json


@dataclass
class Advisory:
    prob_win: float
    size_bias: float
    skip: bool


class BrainAdvisor:
    """Loads a trained sklearn pipeline and emits advisory signals."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        metadata_path: str | Path | None = None,
        size_up_threshold: float = 0.65,
        size_down_threshold: float = 0.4,
        skip_threshold: float = 0.3,
        size_down_factor: float = 0.5,
        size_up_factor: float = 1.5,
    ) -> None:
        self.model = joblib.load(model_path)
        self.size_up_threshold = size_up_threshold
        self.size_down_threshold = size_down_threshold
        self.skip_threshold = skip_threshold
        self.size_down_factor = size_down_factor
        self.size_up_factor = size_up_factor
        self.metadata: Dict[str, Any] = {}
        if metadata_path:
            meta_path = Path(metadata_path)
            if meta_path.exists():
                with meta_path.open("r", encoding="utf-8") as fh:
                    self.metadata = json.load(fh)
        self.feature_columns: Iterable[str] = self.metadata.get("feature_columns", [])

    def advise(self, row: Dict[str, Any]) -> Advisory:
        df = self._prepare_dataframe(row)
        proba = float(self.model.predict_proba(df)[0, 1])
        size_bias = 1.0
        skip = False
        if proba < self.skip_threshold:
            skip = True
            size_bias = 0.0
        elif proba < self.size_down_threshold:
            size_bias = self.size_down_factor
        elif proba > self.size_up_threshold:
            size_bias = self.size_up_factor
        return Advisory(prob_win=proba, size_bias=size_bias, skip=skip)

    def _prepare_dataframe(self, row: Dict[str, Any]) -> pd.DataFrame:
        data = row.copy()
        # ensure timestamps are datetime objects (model expects numeric; they will be dropped)
        for key in ("timestamp_entry", "timestamp_exit"):
            if key in data and isinstance(data[key], str):
                data[key] = pd.to_datetime(data[key])
        df = pd.DataFrame([data])
        expected_cols = self.metadata.get("all_columns") or self.metadata.get("feature_columns")
        if expected_cols:
            for col in expected_cols:
                if col not in df.columns:
                    df[col] = None
            df = df[expected_cols]
        return df


__all__ = ["Advisory", "BrainAdvisor"]
