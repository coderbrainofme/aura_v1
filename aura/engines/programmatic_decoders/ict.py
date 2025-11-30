"""ICT feature computations."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def compute_ict_features(df: pd.DataFrame, price_action: Dict[str, float]) -> Dict[str, float]:
    features: Dict[str, float] = {}
    if df.empty:
        return features

    # Fair value gap detection
    features["ict.fvg_bullish"] = False
    features["ict.fvg_bearish"] = False
    features["ict.fvg_high"] = np.nan
    features["ict.fvg_low"] = np.nan
    features["ict.fvg_age_bars"] = np.nan
    if len(df) >= 3:
        c1 = df.iloc[-3]
        c3 = df.iloc[-1]
        is_bull = c1["high"] < c3["low"]
        is_bear = c1["low"] > c3["high"]
        features["ict.fvg_bullish"] = is_bull
        features["ict.fvg_bearish"] = is_bear

    if features["ict.fvg_bullish"]:
        features["ict.fvg_low"] = df["high"].iloc[-3]
        features["ict.fvg_high"] = df["low"].iloc[-1]
        features["ict.fvg_age_bars"] = 0
        features["ict.fvg_size"] = features["ict.fvg_high"] - features["ict.fvg_low"]
    elif features["ict.fvg_bearish"]:
        features["ict.fvg_high"] = df["low"].iloc[-3]
        features["ict.fvg_low"] = df["high"].iloc[-1]
        features["ict.fvg_age_bars"] = 0
        features["ict.fvg_size"] = features["ict.fvg_low"] - features["ict.fvg_high"]
    else:
        features["ict.fvg_size"] = 0.0

    features["ict.prev_fvg_filled"] = False  # placeholder hook

    # Liquidity sweeps
    if len(df) >= 2:
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        features["ict.bullish_liquidity_sweep"] = bool(latest["low"] < prev["low"] and latest["close"] > prev["low"])
        features["ict.bearish_liquidity_sweep"] = bool(latest["high"] > prev["high"] and latest["close"] < prev["high"])
    else:
        features["ict.bullish_liquidity_sweep"] = False
        features["ict.bearish_liquidity_sweep"] = False

    # Previous highs/lows (simplified rolling windows)
    if len(df) > 96:
        last_24h = df.iloc[-96:]
        features["ict.prev_day_high"] = last_24h["high"].max()
        features["ict.prev_day_low"] = last_24h["low"].min()
    else:
        features["ict.prev_day_high"] = np.nan
        features["ict.prev_day_low"] = np.nan

    if len(df) > 96 * 7:
        last_week = df.iloc[-96 * 7 :]
        features["ict.prev_week_high"] = last_week["high"].max()
        features["ict.prev_week_low"] = last_week["low"].min()
    else:
        features["ict.prev_week_high"] = np.nan
        features["ict.prev_week_low"] = np.nan

    # Structure booleans
    if len(df) >= 2:
        curr = df.iloc[-1]
        prev = df.iloc[-2]
        features["ict.hh"] = curr["high"] > prev["high"]
        features["ict.hl"] = curr["low"] > prev["low"] and curr["high"] < prev["high"]
        features["ict.lh"] = curr["high"] < prev["high"]
        features["ict.ll"] = curr["low"] < prev["low"] and curr["high"] > prev["high"]
    else:
        features["ict.hh"] = False
        features["ict.hl"] = False
        features["ict.lh"] = False
        features["ict.ll"] = False

    atr = price_action.get("pa.atr", np.nan)
    if len(df) >= 1 and atr and not np.isnan(atr) and atr > 0:
        latest = df.iloc[-1]
        displacement = abs(latest["close"] - latest["open"])
        features["ict.displacement_vs_atr"] = displacement / atr
        if features["ict.fvg_size"]:
            features["ict.fvg_displacement_vs_atr"] = features["ict.fvg_size"] / atr
        else:
            features["ict.fvg_displacement_vs_atr"] = 0.0
    else:
        features["ict.displacement_vs_atr"] = np.nan
        features["ict.fvg_displacement_vs_atr"] = np.nan

    if len(df) >= 2:
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        features["ict.dist_to_pdh"] = latest["close"] - prev["high"]
        features["ict.dist_to_pdl"] = latest["close"] - prev["low"]
    else:
        features["ict.dist_to_pdh"] = np.nan
        features["ict.dist_to_pdl"] = np.nan

    # Premium/discount vs prior day midpoint
    pdh, pdl = features.get("ict.prev_day_high"), features.get("ict.prev_day_low")
    if pdh and pdl and not np.isnan(pdh) and not np.isnan(pdl) and pdh != pdl:
        mid = (pdh + pdl) / 2
        features["ict.premium_discount"] = (df["close"].iloc[-1] - mid) / (pdh - pdl)
    else:
        features["ict.premium_discount"] = np.nan

    # Placeholder hooks for breaker/order blocks/MSS
    features["ict.bullish_breaker"] = False
    features["ict.bearish_breaker"] = False
    features["ict.bullish_order_block"] = False
    features["ict.bearish_order_block"] = False
    features["ict.bullish_mss"] = False
    features["ict.bearish_mss"] = False

    return features
