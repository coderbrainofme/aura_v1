"""Utilities for writing live execution logs."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from aura.core.logging_types import LiveExecutionLog


def _live_log_path(symbol: str, bar_time: datetime) -> Path:
    date_str = bar_time.strftime("%Y-%m-%d")
    base = Path("logs") / "live" / symbol.upper()
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{date_str}_executions.jsonl"


def log_live_execution(log: LiveExecutionLog) -> None:
    """Append a live execution log entry to symbol/date JSONL."""

    path = _live_log_path(log.symbol, log.bar_time)
    record = {
        "bar_time": log.bar_time.isoformat(),
        "symbol": log.symbol,
        "timeframe": log.timeframe,
        "features_hash": log.features_hash,
        "signal_id": log.signal_id,
        "order_id": log.order_id,
        "side": log.side,
        "size": log.size,
        "entry_price": log.entry_price,
        "exit_price": log.exit_price,
        "pnl": log.pnl,
        "latency_ms": log.latency_ms,
        "slippage_bps": log.slippage_bps,
        "meta": log.meta or {},
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


__all__ = ["log_live_execution"]
