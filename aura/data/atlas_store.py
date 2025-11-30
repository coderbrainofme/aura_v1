"""Filesystem-backed ATLAS store for Aura_v1."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

try:
    from aura.core.types import Candle
except Exception:  # pragma: no cover
    Candle = None  # type: ignore

try:
    from aura.core.enums import Timeframe
except Exception:  # pragma: no cover
    Timeframe = Any  # type: ignore

from aura.core.config import get_settings
from aura.core.time_utils import ensure_utc


class AtlasStore:
    """Filesystem storage facade for raw/clean candles and features."""

    def __init__(self, base_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self.base_path = Path(base_path or settings.paths.data_root).expanduser().resolve()

    def save_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        candles: List[Any],
        stage: str = "clean",
    ) -> None:
        if Candle is None:
            raise ImportError("Candle model not available. Ensure aura.core.types is populated.")
        dest = self._candle_path(symbol, timeframe, stage)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame([self._candle_to_dict(c) for c in candles])
        df.to_csv(dest, index=False)

    def load_candles(self, symbol: str, timeframe: Timeframe, stage: str = "clean") -> List[Any]:
        path = self._candle_path(symbol, timeframe, stage)
        if not path.exists():
            raise FileNotFoundError(f"Candle file not found: {path}")
        df = pd.read_csv(path, parse_dates=["time"])
        candles = []
        for row in df.to_dict(orient="records"):
            candles.append(self._dict_to_candle(row, timeframe))
        return candles

    def save_features(
        self, symbol: str, timeframe: Timeframe, name: str, df: pd.DataFrame, stage: str = "features"
    ) -> None:
        dest = self.base_path / stage / symbol / f"{self._tf_value(timeframe)}__{name}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False)

    def load_features(
        self, symbol: str, timeframe: Timeframe, name: str, stage: str = "features"
    ) -> pd.DataFrame:
        path = self.base_path / stage / symbol / f"{self._tf_value(timeframe)}__{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Feature file not found: {path}")
        return pd.read_csv(path, parse_dates=True)

    def _candle_path(self, symbol: str, timeframe: Timeframe, stage: str) -> Path:
        return self.base_path / stage / symbol / f"{self._tf_value(timeframe)}.csv"

    @staticmethod
    def _tf_value(tf: Timeframe) -> str:
        if hasattr(tf, "value"):
            return str(getattr(tf, "value"))
        return str(tf)

    @staticmethod
    def _candle_to_dict(candle: Any) -> Dict[str, Any]:
        if hasattr(candle, "dict"):
            data = candle.dict()
        else:
            data = candle.__dict__
        data["time"] = ensure_utc(data["time"])
        for key in ("open", "high", "low", "close", "volume"):
            if key in data and isinstance(data[key], Decimal):
                data[key] = str(data[key])
        return data

    def _dict_to_candle(self, data: Dict[str, Any], timeframe: Timeframe) -> Any:
        if Candle is None:
            raise ImportError("Candle model not available. Ensure aura.core.types is populated.")
        clean = dict(data)
        clean["time"] = ensure_utc(clean["time"])
        for key in ("open", "high", "low", "close", "volume"):
            if key in clean:
                clean[key] = Decimal(str(clean[key]))
        clean.setdefault("timeframe", timeframe)
        return Candle(**clean)  # type: ignore[arg-type]


__all__ = ["AtlasStore"]
