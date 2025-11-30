"""Wyckoff/VSA feature computations."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def compute_wyckoff_features(df: pd.DataFrame, price_action: Dict[str, float]) -> Dict[str, float]:
    features: Dict[str, float] = {}
    if df.empty:
        return features

    def _avg_volume(exclude_last: bool = True) -> float:
        series = df["volume"].iloc[:-1] if exclude_last and len(df) > 1 else df["volume"]
        return float(series.mean()) if len(series) else np.nan

    avg_vol = _avg_volume()
    latest = df.iloc[-1]

    # High volume up/down bars
    if not np.isnan(avg_vol) and avg_vol > 0:
        is_high_volume = latest["volume"] > avg_vol * 1.5
        is_up = latest["close"] > latest["open"]
        is_down = latest["close"] < latest["open"]
        features["wyckoff.high_vol_up_bar"] = bool(is_high_volume and is_up)
        features["wyckoff.high_vol_down_bar"] = bool(is_high_volume and is_down)
    else:
        features["wyckoff.high_vol_up_bar"] = False
        features["wyckoff.high_vol_down_bar"] = False

    # Low volume tests
    if not np.isnan(avg_vol) and avg_vol > 0:
        is_low_volume = latest["volume"] < avg_vol * 0.5
        atr = price_action.get("pa.atr", 0) or 0
        is_small_range = (latest["high"] - latest["low"]) < atr * 0.5 if atr else False
        features["wyckoff.low_vol_test"] = bool(is_low_volume and is_small_range)
    else:
        features["wyckoff.low_vol_test"] = False

    # Accumulation/distribution heuristics
    if len(df) > 20:
        recent_close = df["close"].iloc[-20:]
        recent_volume = df["volume"].iloc[-20:]
        price_range = recent_close.max() - recent_close.min()
        window_range = (df["high"].iloc[-20:-1].max() - df["low"].iloc[-20:-1].min()) if len(df) > 21 else 0
        consolidated = window_range > 0 and price_range < window_range * 0.3
        if consolidated and recent_volume.iloc[-1] > recent_volume.mean() * 1.2:
            move_up = recent_close.iloc[-1] > recent_close.iloc[-5:].mean()
            move_down = recent_close.iloc[-1] < recent_close.iloc[-5:].mean()
            features["wyckoff.accumulation_phase"] = bool(move_up)
            features["wyckoff.distribution_phase"] = bool(move_down)
        else:
            features["wyckoff.accumulation_phase"] = False
            features["wyckoff.distribution_phase"] = False
    else:
        features["wyckoff.accumulation_phase"] = False
        features["wyckoff.distribution_phase"] = False

    features["wyckoff.spring"] = False
    features["wyckoff.upthrust"] = False

    if not np.isnan(avg_vol) and avg_vol > 0:
        is_high_volume = latest["volume"] > avg_vol * 2
        strong_up = (latest["close"] - latest["open"]) > (latest["high"] - latest["low"]) * 0.7
        strong_down = (latest["open"] - latest["close"]) > (latest["high"] - latest["low"]) * 0.7
        features["wyckoff.sos"] = bool(is_high_volume and strong_up)
        features["wyckoff.sow"] = bool(is_high_volume and strong_down)
        range_size = (latest["high"] - latest["low"]) or np.nan
        features["wyckoff.effort_vs_result"] = (latest["volume"] / avg_vol) / range_size if range_size and not np.isnan(range_size) else np.nan
        features["wyckoff.volume_spike"] = bool(latest["volume"] > avg_vol * 3)
    else:
        features["wyckoff.sos"] = False
        features["wyckoff.sow"] = False
        features["wyckoff.effort_vs_result"] = np.nan
        features["wyckoff.volume_spike"] = False

    return features
