"""Strategy-agnostic Brain Advisor inference helper."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from aura.core.features import FeatureVector
from aura.core.strategy import StrategyContext


class BrainAdvisor:
    """Loads a trained Brain model and produces advisory size guidance."""

    MODES = {"off", "advice", "size_bias"}

    def __init__(
        self,
        *,
        model_path: str | None,
        metadata_path: str | None = None,
        feature_names: Optional[List[str]] = None,
        mode: str = "off",
        size_down_threshold: float = 0.35,
        size_up_threshold: float = 0.65,
        size_down_factor: float = 0.5,
        size_up_factor: float = 1.25,
    ) -> None:
        self.mode = (mode or "off").lower()
        if self.mode not in self.MODES:
            self.mode = "off"
        self.model_path = Path(model_path) if model_path else None
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self.feature_names = feature_names or []
        self.size_down_threshold = size_down_threshold
        self.size_up_threshold = size_up_threshold
        self.size_down_factor = size_down_factor
        self.size_up_factor = size_up_factor
        self._onnx_session = None
        self._logistic: Dict[str, np.ndarray] | None = None
        self.active = False
        self.last_error: str | None = None
        self._load_metadata()
        self._load_model()

    def _load_metadata(self) -> None:
        if self.feature_names:
            return
        if self.metadata_path and self.metadata_path.exists():
            try:
                data = json.loads(self.metadata_path.read_text())
                feats = data.get("features")
                if isinstance(feats, list):
                    self.feature_names = [str(name) for name in feats]
            except Exception as exc:  # pragma: no cover - metadata optional
                self.last_error = f"metadata load failed: {exc}"

    def _load_model(self) -> None:
        if not self.model_path or not self.model_path.exists():
            self.mode = "off"
            self.last_error = "model file missing"
            return
        suffix = self.model_path.suffix.lower()
        if suffix == ".json":
            try:
                data = json.loads(self.model_path.read_text())
                self.feature_names = data.get("features", self.feature_names)
                weights = np.array(data.get("weights", []), dtype=np.float64)
                bias = float(data.get("bias", 0.0))
                mean = np.array(data.get("mean", np.zeros_like(weights)), dtype=np.float64)
                std = np.array(data.get("std", np.ones_like(weights)), dtype=np.float64)
                std = np.where(std == 0, 1.0, std)
                self._logistic = {
                    "weights": weights,
                    "bias": bias,
                    "mean": mean,
                    "std": std,
                }
                self.active = self.mode != "off"
            except Exception as exc:  # pragma: no cover - invalid model
                self.last_error = f"model parse failed: {exc}"
                self.active = False
        elif suffix == ".onnx":
            try:  # pragma: no cover - onnxruntime optional
                import onnxruntime as ort  # type: ignore

                self._onnx_session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
                self.active = self.mode != "off"
            except Exception as exc:  # pragma: no cover - runtime optional
                self.last_error = f"onnx load failed: {exc}"
                self.active = False
        else:
            self.last_error = f"unsupported model format: {self.model_path.suffix}"
            self.active = False

    def predict(
        self,
        features: FeatureVector,
        context: StrategyContext,
        strategy_name: str,
    ) -> Dict[str, Any]:
        if not self.active or self.mode == "off":
            return {
                "mode": "off",
                "p_win": 0.5,
                "size_bias": 1.0,
                "notes": self.last_error or "brain_off",
            }
        vector = self._build_feature_vector(features)
        prob = self._infer(vector)
        size_bias = 1.0
        if self.mode == "size_bias":
            if prob <= self.size_down_threshold:
                size_bias = self.size_down_factor
            elif prob >= self.size_up_threshold:
                size_bias = self.size_up_factor
        return {
            "mode": self.mode,
            "p_win": prob,
            "size_bias": float(np.clip(size_bias, 0.5, 1.5)),
            "notes": strategy_name,
        }

    def _build_feature_vector(self, feature_vector: FeatureVector) -> np.ndarray:
        values = feature_vector.values
        vector = []
        for name in self.feature_names:
            raw_key = name
            val = values.get(raw_key)
            if val is None and raw_key.startswith("feature_"):
                base = raw_key.replace("feature_", "").replace("__", "#TEMP#")
                base = base.replace("_", ".").replace("#TEMP#", "_")
                val = values.get(base)
            if isinstance(val, bool):
                val = float(val)
            if val is None:
                val = 0.0
            vector.append(float(val))
        return np.array(vector, dtype=np.float64)

    def _infer(self, vector: np.ndarray) -> float:
        if self._onnx_session is not None:
            try:  # pragma: no cover - requires onnxruntime
                input_name = self._onnx_session.get_inputs()[0].name
                ort_inputs = {input_name: vector.reshape(1, -1).astype(np.float32)}
                pred = self._onnx_session.run(None, ort_inputs)[0]
                return float(pred.reshape(-1)[0])
            except Exception as exc:
                self.last_error = f"onnx inference failed: {exc}"
        if self._logistic is not None:
            weights = self._logistic["weights"]
            bias = self._logistic["bias"]
            mean = self._logistic["mean"]
            std = self._logistic["std"]
            std = np.where(std == 0, 1.0, std)
            z = ((vector - mean) / std) @ weights + bias
            return float(1.0 / (1.0 + np.exp(-z)))
        return 0.5


__all__ = ["BrainAdvisor"]
