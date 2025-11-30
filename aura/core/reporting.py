"""Reporting helpers for backtest and clinical runs."""
from __future__ import annotations

import statistics
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Tuple

from aura.core.results import BacktestResult, PhaseResult


def _trade_strategy_name(trade) -> str:
    context = getattr(trade, "context", None) or {}
    name = context.get("strategy_name")
    if isinstance(name, str):
        return name
    signal_meta = context.get("signal", {}) if isinstance(context, dict) else {}
    meta_name = signal_meta.get("meta", {}).get("strategy_name") if isinstance(signal_meta, dict) else None
    return str(meta_name) if meta_name else "unknown"


def summarize_backtest(result: BacktestResult) -> Dict[str, Any]:
    trades = result.trades
    pnl_values = [float(trade.pnl or 0.0) for trade in trades if trade.pnl is not None]
    total_pnl = sum(pnl_values)
    wins = [p for p in pnl_values if p > 0]
    losses = [p for p in pnl_values if p < 0]
    win_rate = (len(wins) / len(pnl_values) * 100.0) if pnl_values else 0.0
    avg_trade = (total_pnl / len(pnl_values)) if pnl_values else 0.0

    strategy_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "strategy": "",
        "trades": 0,
        "wins": 0,
        "losses": 0,
        "pnl": 0.0,
        "max_loss": 0.0,
    })

    for trade in trades:
        name = _trade_strategy_name(trade)
        stats = strategy_stats[name]
        stats["strategy"] = name
        stats["trades"] += 1
        pnl = float(trade.pnl or 0.0)
        if pnl > 0:
            stats["wins"] += 1
        elif pnl < 0:
            stats["losses"] += 1
            stats["max_loss"] = min(stats["max_loss"], pnl)
        stats["pnl"] += pnl

    for stats in strategy_stats.values():
        if stats["trades"]:
            stats["win_rate_pct"] = round(stats["wins"] / stats["trades"] * 100.0, 2)
        else:
            stats["win_rate_pct"] = 0.0

    guardian_summary = defaultdict(int)
    for event in result.guardian_events:
        key = event.get("type", "event")
        strategy_name = event.get("strategy_name")
        if strategy_name:
            guardian_summary[f"{key}:{strategy_name}"] += 1
        else:
            guardian_summary[key] += 1

    return {
        "config": {
            "symbol": result.config.symbol,
            "timeframe": result.config.timeframe,
            "start": result.config.start.isoformat(),
            "end": result.config.end.isoformat(),
            "phase": result.config.phase.value,
        },
        "overview": {
            "trades": len(trades),
            "total_pnl": round(total_pnl, 2),
            "win_rate_pct": round(win_rate, 2),
            "avg_trade": round(avg_trade, 3),
            "max_drawdown_pct": round(result.max_drawdown_pct, 2),
            "sharpe": result.sharpe,
            "sortino": result.sortino,
            "risk_violations": len(result.risk_violations),
        },
        "strategies": sorted(strategy_stats.values(), key=lambda x: x["pnl"], reverse=True),
        "guardian": dict(guardian_summary),
    }


def render_backtest_markdown(summary: Dict[str, Any]) -> str:
    cfg = summary["config"]
    overview = summary["overview"]
    lines = [
        f"# Backtest Report: {cfg['symbol']} {cfg['timeframe']} ({cfg['phase']})",
        "",
        f"Period: {cfg['start']} → {cfg['end']}",
        "",
        "## Overview",
        f"- Trades: {overview['trades']}",
        f"- Total PnL: {overview['total_pnl']:.2f}",
        f"- Win rate: {overview['win_rate_pct']:.2f}%",
        f"- Avg trade: {overview['avg_trade']:.3f}",
        f"- Max drawdown: {overview['max_drawdown_pct']:.2f}%",
        f"- Sharpe: {overview['sharpe']}",
        f"- Sortino: {overview['sortino']}",
        f"- Risk violations: {overview['risk_violations']}",
        "",
        "## Per-Strategy Performance",
    ]

    if summary["strategies"]:
        lines.append("| Strategy | Trades | Win% | PnL | Max Loss |")
        lines.append("| --- | --- | --- | --- | --- |")
        for stats in summary["strategies"]:
            lines.append(
                f"| {stats['strategy']} | {stats['trades']} | {stats['win_rate_pct']:.2f}% | "
                f"{stats['pnl']:.2f} | {stats['max_loss']:.2f} |"
            )
    else:
        lines.append("No strategy level data available.")

    lines.append("")
    lines.append("## Guardian Events")
    if summary["guardian"]:
        for key, count in summary["guardian"].items():
            lines.append(f"- {key}: {count}")
    else:
        lines.append("- None recorded.")

    return "\n".join(lines)


def summarize_phase_result(phase_result: PhaseResult) -> Dict[str, Any]:
    rows = []
    pnls: List[float] = []
    drawdowns: List[float] = []
    per_strategy: Dict[str, List[float]] = defaultdict(list)

    for result in phase_result.results:
        summary = summarize_backtest(result)
        pnl = summary["overview"]["total_pnl"]
        pnls.append(pnl)
        drawdowns.append(summary["overview"]["max_drawdown_pct"])
        rows.append(
            {
                "symbol": summary["config"]["symbol"],
                "timeframe": summary["config"]["timeframe"],
                "start": summary["config"]["start"],
                "end": summary["config"]["end"],
                "pnl": pnl,
                "max_dd": summary["overview"]["max_drawdown_pct"],
                "trades": summary["overview"]["trades"],
            }
        )
        for strat in summary["strategies"]:
            per_strategy[strat["strategy"]].append(strat["pnl"])

    overall = {
        "phase": phase_result.phase.value,
        "variants": len(rows),
        "median_pnl": statistics.median(pnls) if pnls else 0.0,
        "best_pnl": max(pnls) if pnls else 0.0,
        "worst_pnl": min(pnls) if pnls else 0.0,
        "avg_drawdown": statistics.mean(drawdowns) if drawdowns else 0.0,
    }

    strategy_classification = {}
    for name, values in per_strategy.items():
        span = (max(values) - min(values)) if values else 0.0
        denom = abs(statistics.median(values)) + 1e-6 if values else 1.0
        dispersion = span / denom
        if dispersion < 0.3:
            label = "stable"
        elif dispersion < 1.0:
            label = "fragile"
        else:
            label = "trash"
        strategy_classification[name] = {
            "label": label,
            "median": statistics.median(values),
            "best": max(values),
            "worst": min(values),
        }

    return {
        "overall": overall,
        "runs": rows,
        "strategy_classification": strategy_classification,
    }


def render_clinical_markdown(summary: Dict[str, Any]) -> str:
    overall = summary["overall"]
    lines = [
        f"# Clinical Report ({overall['phase']})",
        "",
        f"- Variants: {overall['variants']}",
        f"- Median PnL: {overall['median_pnl']:.2f}",
        f"- Best PnL: {overall['best_pnl']:.2f}",
        f"- Worst PnL: {overall['worst_pnl']:.2f}",
        f"- Avg drawdown: {overall['avg_drawdown']:.2f}%",
        "",
        "## Run Overview",
    ]

    if summary["runs"]:
        lines.append("| Start | End | Trades | PnL | Max DD |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in summary["runs"]:
            lines.append(
                f"| {row['start']} | {row['end']} | {row['trades']} | "
                f"{row['pnl']:.2f} | {row['max_dd']:.2f}% |"
            )
    else:
        lines.append("No runs available.")

    lines.append("")
    lines.append("## Strategy Stability")
    if summary["strategy_classification"]:
        for name, stats in summary["strategy_classification"].items():
            lines.append(
                f"- **{name}** → {stats['label']} "
                f"(median={stats['median']:.2f}, best={stats['best']:.2f}, worst={stats['worst']:.2f})"
            )
    else:
        lines.append("- No per-strategy data.")

    return "\n".join(lines)


__all__ = [
    "summarize_backtest",
    "render_backtest_markdown",
    "summarize_phase_result",
    "render_clinical_markdown",
]
