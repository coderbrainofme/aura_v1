"""Programmatic decoder engine package."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

from aura.core.features import BASE_V1_SCHEMA, FeatureSchema, FeatureVector
from aura.core.types import Candle
from aura.engines.programmatic_decoders import ict, price_action, sessions, wyckoff
from aura.engines.programmatic_decoders.profiles import DecoderProfile


@dataclass
class ProgrammaticDecoderEngine:
    """Generates feature vectors from candle history."""

    profile: DecoderProfile = field(default_factory=DecoderProfile.default)
    profile_path: str | None = None
    profile_name: str = "default"
    schema: FeatureSchema = field(default_factory=lambda: BASE_V1_SCHEMA)
    _history: List[Candle] = field(default_factory=list, init=False)
    rsi_period: int = field(init=False)
    atr_period: int = field(init=False)

    def __post_init__(self) -> None:
        # Optionally override profile from a yaml file (env or passed path)
        env_path = None
        try:
            env_path = os.getenv("AURA_DECODER_PROFILE_PATH")
        except Exception:
            env_path = None
        path = self.profile_path or env_path
        if path:
            self.profile = DecoderProfile.from_yaml(path, self.profile_name)
        self.rsi_period = self.profile.rsi_period
        self.atr_period = self.profile.atr_period

    def run_batch(self, candles: Sequence[Candle]) -> List[FeatureVector]:
        df = self._candles_to_df(candles)
        vectors: List[FeatureVector] = []
        for idx in range(len(df)):
            sub_df = df.iloc[: idx + 1]
            history_slice = list(candles[: idx + 1])
            vectors.append(self._compute_vector(sub_df, history_slice))
        return vectors

    def update_streaming(self, candle: Candle) -> FeatureVector:
        self._history.append(candle)
        df = self._candles_to_df(self._history)
        return self._compute_vector(df, self._history)

    def generate_features(self, historical_candles: Sequence[Candle]) -> Dict[str, object]:
        vectors = self.run_batch(historical_candles)
        if not vectors:
            return {}
        return vectors[-1].values

    def _compute_vector(self, df: pd.DataFrame, history: Sequence[Candle]) -> FeatureVector:
        pa_features = price_action.compute_price_action_features(df, self.profile)
        ict_features = ict.compute_ict_features(df, pa_features)
        wyckoff_features = wyckoff.compute_wyckoff_features(df, pa_features)
        session_features = sessions.compute_session_features(list(history), self.profile)

        combined: Dict[str, object] = {}
        combined.update(pa_features)
        combined.update(ict_features)
        combined.update(wyckoff_features)
        combined.update(session_features)

        filtered = {name: combined.get(name) for name in self.schema.names()}
        timestamp = df.index[-1].to_pydatetime()
        return FeatureVector(timestamp=timestamp, values=filtered)

    def _candles_to_df(self, candles: Sequence[Candle]) -> pd.DataFrame:
        rows = [c.model_dump() for c in candles]
        if not rows:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"]).set_index(
                pd.Index([], name="time")
            )
        df = pd.DataFrame(rows)
        df["close"] = df["close"].astype(float)
        df["high"] = df["high"].astype(float)
        df["low"] = df["low"].astype(float)
        df["open"] = df["open"].astype(float)
        df["volume"] = df["volume"].astype(float)
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time")
        return df


__all__ = ["ProgrammaticDecoderEngine", "DecoderProfile"]
