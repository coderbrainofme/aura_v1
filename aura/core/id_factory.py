"""ID and run identifier helpers for Aura_v1."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import UUID


def new_uuid() -> UUID:
    """Return a new UUID v4."""
    return uuid.uuid4()


def new_run_id(prefix: str = "run") -> str:
    """Return a run id like `run-YYYYMMDD-HHMMSS-8hex`."""
    now = datetime.now(timezone.utc)
    suffix = uuid.uuid4().hex[:8]
    return f"{prefix}-{now:%Y%m%d-%H%M%S}-{suffix}"


def format_strategy_id(family: str, specialist_id: str) -> str:
    """Format a strategy identifier for logging/metrics."""
    return f"{family.upper()}__{specialist_id.upper()}"


__all__ = ["new_uuid", "new_run_id", "format_strategy_id"]
