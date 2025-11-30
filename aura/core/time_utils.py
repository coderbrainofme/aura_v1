"""Canonical time helpers for Aura_v1.

All datetimes are normalized to timezone-aware UTC.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

try:
    from .enums import Timeframe
except Exception:  # pragma: no cover - fallback if enums not yet populated
    Timeframe = Any  # type: ignore


def now_utc() -> datetime:
    """Return the current UTC time."""
    return datetime.now(timezone.utc)


def ensure_utc(dt: datetime) -> datetime:
    """Ensure a datetime is timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def align_to_timeframe(dt: datetime, tf: Timeframe) -> datetime:
    """Align a datetime to the bar open for the given timeframe."""
    dt = ensure_utc(dt)
    value = _timeframe_value(tf)

    if value == "1m":
        minute = dt.minute
        return dt.replace(second=0, microsecond=0, minute=minute)
    if value == "5m":
        minute = (dt.minute // 5) * 5
        return dt.replace(minute=minute, second=0, microsecond=0)
    if value == "15m":
        minute = (dt.minute // 15) * 15
        return dt.replace(minute=minute, second=0, microsecond=0)
    if value == "1h":
        return dt.replace(minute=0, second=0, microsecond=0)
    if value == "4h":
        hour = (dt.hour // 4) * 4
        return dt.replace(hour=hour, minute=0, second=0, microsecond=0)
    if value == "1d":
        return dt.replace(hour=0, minute=0, second=0, microsecond=0)
    if value == "1w":
        # Align to Monday 00:00 UTC for weekly bars.
        aligned_date = (dt - timedelta(days=dt.weekday())).date()
        return datetime.combine(aligned_date, datetime.min.time(), tzinfo=timezone.utc)

    return dt


def timeframe_to_timedelta(tf: Timeframe) -> timedelta:
    """Convert a timeframe to a timedelta."""
    if hasattr(tf, "to_timedelta"):
        return tf.to_timedelta()  # type: ignore[attr-defined]
    value = _timeframe_value(tf)
    mapping = {
        "1m": timedelta(minutes=1),
        "5m": timedelta(minutes=5),
        "15m": timedelta(minutes=15),
        "1h": timedelta(hours=1),
        "4h": timedelta(hours=4),
        "1d": timedelta(days=1),
        "1w": timedelta(weeks=1),
    }
    if value not in mapping:
        raise ValueError(f"Unsupported timeframe: {value}")
    return mapping[value]


def to_iso_8601(dt: datetime) -> str:
    """Serialize a datetime to ISO-8601 (UTC)."""
    return ensure_utc(dt).isoformat()


def from_iso_8601(s: str) -> datetime:
    """Parse an ISO-8601 string into a UTC datetime."""
    return ensure_utc(datetime.fromisoformat(s))


def _timeframe_value(tf: Timeframe) -> str:
    """Return the string value of a timeframe-like object."""
    if hasattr(tf, "value"):
        return str(getattr(tf, "value"))
    return str(tf)


__all__ = [
    "now_utc",
    "ensure_utc",
    "align_to_timeframe",
    "timeframe_to_timedelta",
    "to_iso_8601",
    "from_iso_8601",
]
