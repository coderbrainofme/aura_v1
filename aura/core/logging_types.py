"""Dataclasses for execution logging."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional


@dataclass
class LiveExecutionLog:
    bar_time: datetime
    symbol: str
    timeframe: str
    features_hash: str
    signal_id: str
    order_id: str
    side: str
    size: float
    entry_price: float
    exit_price: Optional[float]
    pnl: Optional[float]
    latency_ms: Optional[float]
    slippage_bps: Optional[float]
    meta: Optional[dict[str, Any]] = None


@dataclass
class BacktestExecutionLog:
    bar_time: datetime
    symbol: str
    timeframe: str
    signal_id: str
    side: str
    size: float
    entry_price: float
    exit_price: float
    pnl: float
    meta: Optional[dict[str, Any]] = None


__all__ = ["LiveExecutionLog", "BacktestExecutionLog"]
