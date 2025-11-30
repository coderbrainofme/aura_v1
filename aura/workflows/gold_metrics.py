"""Aggregation helpers for GOLD backtest metrics."""
from __future__ import annotations

import math
import statistics
from typing import Dict, List

from aura.core.results import BacktestResult
from aura.core.types import TradeRecord


def _trade_strategy_name(trade: TradeRecord) -> str:
    context = getattr(trade, "context", None) or {}
    name = context.get("strategy_name") if isinstance(context, dict) else None
    if isinstance(name, str) and name:
        return name
    signal = context.get("signal") if isinstance(context, dict) else None
    if isinstance(signal, dict):
        meta = signal.get("meta")
        if isinstance(meta, dict):
            meta_name = meta.get("strategy_name")
            if isinstance(meta_name, str) and meta_name:
                return meta_name
    return "unknown"


def _trade_r_multiple(trade: TradeRecord) -> float:
    context = getattr(trade, "context", None) or {}
    risk = context.get("risk") if isinstance(context, dict) else None
    risk_cash = None
    if isinstance(risk, dict):
        risk_cash = risk.get("risk_per_trade_cash")
    pnl = float(trade.pnl or 0.0)
    return pnl / float(risk_cash) if risk_cash else 0.0


def _max_drawdown_pct(trades: List[TradeRecord], equity_ref: float) -> float:
    if not trades:
        return 0.0
    cumulative = 0.0
    peak = 0.0
    max_dd = 0.0
    ordered = sorted(trades, key=lambda t: t.exit_time or t.entry_time)
    for trade in ordered:
        cumulative += float(trade.pnl or 0.0)
        peak = max(peak, cumulative)
        drawdown = peak - cumulative
        if drawdown > max_dd:
            max_dd = drawdown
    if equity_ref <= 0:
        return max_dd
    return (max_dd / equity_ref) * 100.0


def _sharpe(pnls: List[float]) -> float | None:
    if len(pnls) < 2:
        return None
    mean = statistics.mean(pnls)
    std = statistics.pstdev(pnls)
    if std == 0:
        return None
    return mean / std


def _sortino(pnls: List[float]) -> float | None:
    losses = [p for p in pnls if p < 0]
    if not pnls or not losses:
        return None
    mean = statistics.mean(pnls)
    downside = math.sqrt(sum((p - 0.0) ** 2 for p in losses) / len(losses))
    if downside == 0:
        return None
    return mean / downside


def summarize_overall(results: List[BacktestResult], equity_ref: float) -> Dict[str, float | int | None]:
    trades = [trade for result in results for trade in result.trades]
    pnls = [float(trade.pnl or 0.0) for trade in trades]
    total_pnl = sum(pnls)
    total_r = sum(_trade_r_multiple(trade) for trade in trades)
    win_rate = (sum(1 for pnl in pnls if pnl > 0) / len(pnls) * 100.0) if pnls else 0.0
    max_dd_pct = max((result.max_drawdown_pct for result in results), default=0.0)
    sharpe_values = [result.sharpe for result in results if result.sharpe is not None]
    sortino_values = [result.sortino for result in results if result.sortino is not None]
    sharpe = statistics.mean(sharpe_values) if sharpe_values else None
    sortino = statistics.mean(sortino_values) if sortino_values else None
    return {
        "trade_count": len(trades),
        "net_pnl": total_pnl,
        "total_r": total_r,
        "win_rate_pct": win_rate,
        "max_drawdown_pct": max_dd_pct,
        "sharpe": sharpe,
        "sortino": sortino,
    }


def summarize_per_strategy(results: List[BacktestResult], equity_ref: float) -> Dict[str, Dict[str, float | int | None]]:
    trades_by_strategy: Dict[str, List[TradeRecord]] = {}
    for result in results:
        for trade in result.trades:
            name = _trade_strategy_name(trade)
            trades_by_strategy.setdefault(name, []).append(trade)

    summary: Dict[str, Dict[str, float | int | None]] = {}
    for name, trades in trades_by_strategy.items():
        pnls = [float(trade.pnl or 0.0) for trade in trades]
        total_pnl = sum(pnls)
        total_r = sum(_trade_r_multiple(trade) for trade in trades)
        win_rate = (sum(1 for pnl in pnls if pnl > 0) / len(pnls) * 100.0) if pnls else 0.0
        summary[name] = {
            "trade_count": len(trades),
            "net_pnl": total_pnl,
            "total_r": total_r,
            "win_rate_pct": win_rate,
            "max_drawdown_pct": _max_drawdown_pct(trades, equity_ref),
            "sharpe": _sharpe(pnls),
            "sortino": _sortino(pnls),
        }
    return summary


def summarize_results(results: List[BacktestResult], equity_ref: float) -> Dict[str, object]:
    return {
        "overall": summarize_overall(results, equity_ref),
        "per_strategy": summarize_per_strategy(results, equity_ref),
    }


__all__ = ["summarize_overall", "summarize_per_strategy", "summarize_results"]
