"""
Rule-based pattern labeler for chart windows.

Generates lightweight, interpretable tags from OHLC(+optional feature) windows
to bootstrap supervision for the Visual CNN classification head and to enrich
Pass 1/2 logs with human-readable context.
"""

from typing import Dict, Iterable, List, Sequence, Set
import pandas as pd
import numpy as np

# Ordered schema used by the CNN classification head.
PATTERN_TAGS: List[str] = [
    "bullish_engulfing",
    "bearish_engulfing",
    "tweezer_bottom",
    "tweezer_top",
    "hammer",
    "shooting_star",
    "inside_bar",
    "outside_bar",
    "morning_star",
    "evening_star",
    "three_push_down",
    "three_push_up",
    "nr4_nr7_squeeze",
    "bb_extreme_high",
    "bb_extreme_low",
    "liquidity_grab_low",
    "liquidity_grab_high",
    "fvg_bearish_context",
    "fvg_bullish_context",
]


def _body_size(o: float, c: float) -> float:
    return abs(c - o)


def _range_size(h: float, l: float) -> float:
    return h - l


def _is_small_body(o: float, c: float, h: float, l: float, thresh: float = 0.25) -> bool:
    rng = _range_size(h, l)
    if rng == 0:
        return False
    return _body_size(o, c) <= rng * thresh


def _close_near(extreme: float, close: float, rng: float, pct: float = 0.2) -> bool:
    if rng == 0:
        return False
    return abs(extreme - close) <= rng * pct


def _bb_extremes(row: pd.Series) -> Iterable[str]:
    tags = []
    if "BBP_20_2.0_2.0" in row:
        if row["BBP_20_2.0_2.0"] >= 1.0:
            tags.append("bb_extreme_high")
        if row["BBP_20_2.0_2.0"] <= 0.0:
            tags.append("bb_extreme_low")
    return tags


def label_window(window: pd.DataFrame) -> List[str]:
    """
    Produce a set of pattern tags for a rolling OHLC window.

    Args:
        window: DataFrame with columns open, high, low, close (case-insensitive).

    Returns:
        List of tags from PATTERN_TAGS that were detected.
    """
    if window.empty:
        return []

    df = window.copy()
    # Normalize column names
    df.columns = [c.lower() for c in df.columns]
    required = {"open", "high", "low", "close"}
    if not required.issubset(set(df.columns)):
        return []

    tags: Set[str] = set()
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else None
    prev2 = df.iloc[-3] if len(df) >= 3 else None
    rng = _range_size(last["high"], last["low"])

    # Candlestick archetypes
    if prev is not None:
        # Engulfing
        if last["close"] > last["open"] and prev["close"] < prev["open"] and last["close"] >= prev["open"] and last["open"] <= prev["close"]:
            tags.add("bullish_engulfing")
        if last["close"] < last["open"] and prev["close"] > prev["open"] and last["open"] >= prev["close"] and last["close"] <= prev["open"]:
            tags.add("bearish_engulfing")

        # Tweezer top/bottom
        wick_tol = rng * 0.1 if rng else 0
        if abs(last["high"] - prev["high"]) <= wick_tol:
            if _close_near(last["high"], last["close"], rng, 0.25) and _close_near(prev["high"], prev["close"], _range_size(prev["high"], prev["low"]), 0.25):
                tags.add("tweezer_top")
        if abs(last["low"] - prev["low"]) <= wick_tol:
            if _close_near(last["low"], last["close"], rng, 0.25) and _close_near(prev["low"], prev["close"], _range_size(prev["high"], prev["low"]), 0.25):
                tags.add("tweezer_bottom")

    # Pin bars / hammers / shooting stars
    upper_wick = last["high"] - max(last["open"], last["close"])
    lower_wick = min(last["open"], last["close"]) - last["low"]
    if rng > 0:
        if lower_wick >= rng * 0.5 and _is_small_body(last["open"], last["close"], last["high"], last["low"]):
            tags.add("hammer")
        if upper_wick >= rng * 0.5 and _is_small_body(last["open"], last["close"], last["high"], last["low"]):
            tags.add("shooting_star")

    # Inside / outside bars
    if prev is not None:
        if last["high"] <= prev["high"] and last["low"] >= prev["low"]:
            tags.add("inside_bar")
        if last["high"] >= prev["high"] and last["low"] <= prev["low"]:
            tags.add("outside_bar")

    # Morning/Evening star (simple heuristic)
    if prev2 is not None:
        if (
            prev2["close"] < prev2["open"]
            and _is_small_body(prev["open"], prev["close"], prev["high"], prev["low"], 0.35)
            and last["close"] > last["open"]
            and last["close"] > (prev2["open"] + prev2["close"]) / 2
        ):
            tags.add("morning_star")
        if (
            prev2["close"] > prev2["open"]
            and _is_small_body(prev["open"], prev["close"], prev["high"], prev["low"], 0.35)
            and last["close"] < last["open"]
            and last["close"] < (prev2["open"] + prev2["close"]) / 2
        ):
            tags.add("evening_star")

    # Three-push patterns (3 consecutive higher highs or lower lows)
    if len(df) >= 5:
        highs = df["high"].tail(5)
        lows = df["low"].tail(5)
        if highs.is_monotonic_increasing:
            tags.add("three_push_up")
        if lows.is_monotonic_decreasing:
            tags.add("three_push_down")

    # NR4/NR7 squeeze on the last bar
    if len(df) >= 7:
        last_range = _range_size(last["high"], last["low"])
        if last_range <= df["high"].tail(4).sub(df["low"].tail(4)).max():
            tags.add("nr4_nr7_squeeze")
        if last_range <= df["high"].tail(7).sub(df["low"].tail(7)).max():
            tags.add("nr4_nr7_squeeze")

    # Bollinger extremes if present
    tags.update(_bb_extremes(last))

    # ICT context flags if present
    if "ict.bullish_fvg_mitigated" in df.columns and df["ict.bullish_fvg_mitigated"].iloc[-1]:
        tags.add("fvg_bullish_context")
    if "ict.bearish_fvg_mitigated" in df.columns and df["ict.bearish_fvg_mitigated"].iloc[-1]:
        tags.add("fvg_bearish_context")

    return [t for t in PATTERN_TAGS if t in tags]


def to_multi_hot(tags: Sequence[str]) -> np.ndarray:
    """Convert a tag list into a fixed-order multi-hot vector."""
    vec = np.zeros(len(PATTERN_TAGS), dtype=np.float32)
    for tag in tags:
        if tag in PATTERN_TAGS:
            vec[PATTERN_TAGS.index(tag)] = 1.0
    return vec
