"""Live vs backtest reconciliation utilities."""
from __future__ import annotations

from collections import deque
from datetime import date, datetime
from typing import Deque, Dict, List, Tuple

from aura.core.logging_types import BacktestExecutionLog, LiveExecutionLog


def _normalize_time(dt: datetime) -> datetime:
    return dt.replace(second=0, microsecond=0)


def _group_logs_by_side_time(logs: List[LiveExecutionLog | BacktestExecutionLog]) -> Dict[Tuple[str, datetime], Deque]:
    grouped: Dict[Tuple[str, datetime], Deque] = {}
    for log in logs:
        key = (log.side.lower(), _normalize_time(log.bar_time))
        grouped.setdefault(key, deque()).append(log)
    return grouped


def reconcile_day(
    symbol: str,
    timeframe: str,
    trade_date: date,
    live_logs: List[LiveExecutionLog],
    backtest_logs: List[BacktestExecutionLog],
) -> Dict[str, object]:
    """Compare live vs backtest executions for a specific day."""

    live_grouped = _group_logs_by_side_time([log for log in live_logs if log.symbol == symbol])
    matched = 0
    slippage_sum = 0.0
    backtest_only: List[BacktestExecutionLog] = []

    for bt_log in backtest_logs:
        if bt_log.symbol != symbol:
            continue
        key = (bt_log.side.lower(), _normalize_time(bt_log.bar_time))
        queue = live_grouped.get(key)
        if queue and queue:
            live_log = queue.popleft()
            matched += 1
            slippage = (live_log.entry_price - bt_log.entry_price) / bt_log.entry_price * 10_000.0
            slippage_sum += slippage
        else:
            backtest_only.append(bt_log)

    missing_live = [
        {
            "bar_time": log.bar_time.isoformat(),
            "side": log.side,
            "size": log.size,
        }
        for log in backtest_only
    ]
    missing_backtest = [
        {
            "bar_time": log.bar_time.isoformat(),
            "side": log.side,
            "size": log.size,
        }
        for queue in live_grouped.values()
        for log in queue
    ]

    match_rate = matched / len(backtest_logs) if backtest_logs else 1.0
    avg_slippage = slippage_sum / matched if matched else None
    backtest_pnl = sum(log.pnl for log in backtest_logs)
    live_pnl = sum(log.pnl or 0.0 for log in live_logs)

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "date": trade_date.isoformat(),
        "total_backtest_trades": len(backtest_logs),
        "total_live_trades": len(live_logs),
        "matched_trades": matched,
        "match_rate": match_rate,
        "avg_slippage_bps": avg_slippage,
        "missing_live_trades": missing_live,
        "missing_backtest_trades": missing_backtest,
        "pnl_diff": backtest_pnl - live_pnl,
    }


__all__ = ["reconcile_day"]
