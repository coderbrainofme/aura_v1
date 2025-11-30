from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import yaml


@dataclass
class DecoderProfile:
    """Configurable thresholds and windows for decoder computations."""

    name: str = "default"
    rsi_period: int = 14
    atr_period: int = 14
    ema_fast: int = 21
    ema_slow: int = 55
    compression_window: int = 20
    volume_window: int = 20
    killzone_london: Tuple[int, int] = (7, 10)  # UTC hours
    killzone_newyork: Tuple[int, int] = (13, 16)  # UTC hours

    @classmethod
    def from_yaml(cls, path: str | Path, profile: str = "default") -> "DecoderProfile":
        data = yaml.safe_load(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError(f"Invalid decoder profile file: {path}")
        raw = data.get(profile) or data.get("default") or {}
        return cls(name=profile, **raw)

    @classmethod
    def default(cls) -> "DecoderProfile":
        return cls()

