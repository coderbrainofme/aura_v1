"""Session/time feature computations."""
from __future__ import annotations

from datetime import timedelta
from typing import Dict, List

import numpy as np

from aura.engines.programmatic_decoders.profiles import DecoderProfile
from aura.core.types import Candle


def compute_session_features(history: List[Candle], profile: DecoderProfile) -> Dict[str, float]:
    features: Dict[str, float] = {}
    if not history:
        return features

    latest_candle = history[-1]
    latest_time = latest_candle.time

    features["time.hour"] = latest_time.hour
    features["time.day_of_week"] = latest_time.weekday()

    hour = latest_time.hour
    if 0 <= hour < 8:
        session = "ASIA"
    elif 8 <= hour < 16:
        session = "LONDON"
    else:
        session = "NEW_YORK"
    features["time.session"] = session

    session_start_hour = 0
    if session == "LONDON":
        session_start_hour = 8
    elif session == "NEW_YORK":
        session_start_hour = 16
    session_start = latest_time.replace(hour=session_start_hour, minute=0, second=0, microsecond=0)
    features["time.minutes_since_session_open"] = (latest_time - session_start).total_seconds() / 60

    next_session_hour = 0
    if session == "ASIA":
        next_session_hour = 8
    elif session == "LONDON":
        next_session_hour = 16
    next_session = latest_time.replace(hour=next_session_hour, minute=0, second=0, microsecond=0)
    if next_session < latest_time:
        next_session += timedelta(days=1)
    features["time.minutes_to_next_session"] = (next_session - latest_time).total_seconds() / 60

    session_end_hour = 0
    if session == "ASIA":
        session_end_hour = profile.killzone_london[0]
    elif session == "LONDON":
        session_end_hour = profile.killzone_newyork[0]
    session_end = latest_time.replace(hour=session_end_hour, minute=0, second=0, microsecond=0)
    if session == "NEW_YORK":
        session_end += timedelta(days=1)
    if session_end < latest_time:
        features["time.minutes_to_session_end"] = 0.0
    else:
        features["time.minutes_to_session_end"] = (session_end - latest_time).total_seconds() / 60

    # Killzones (UTC heuristics)
    killzone = "NONE"
    is_killzone = False
    l_start, l_end = profile.killzone_london
    ny_start, ny_end = profile.killzone_newyork
    if l_start <= hour < l_end:
        killzone = "LONDON_KILLZONE"
        is_killzone = True
    elif ny_start <= hour < ny_end:
        killzone = "NEW_YORK_KILLZONE"
        is_killzone = True
    features["time.session_killzone"] = killzone
    features["time.is_killzone"] = 1 if is_killzone else 0

    # Session overlap (London/NY)
    features["time.session_overlap"] = 1 if 12 <= hour < 17 else 0

    features["time.day_of_month"] = latest_time.day
    features["time.week_of_year"] = latest_time.isocalendar()[1]
    features["time.month_of_year"] = latest_time.month
    features["time.quarter_of_year"] = (latest_time.month - 1) // 3 + 1
    features["time.is_trading_hour"] = 1 if (7 <= latest_time.hour < 22) else 0
    features["time.is_trading_day"] = 1 if latest_time.weekday() < 5 else 0

    return features
