"""Result dataclasses + serialization helpers for simulations and backtests."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Tuple

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.logging_types import BacktestExecutionLog
from aura.core.types import TradeRecord


@dataclass
class BacktestResult:
    """Aggregate output from a single backtest run."""

    config: BacktestConfig
    trades: List[TradeRecord] = field(default_factory=list)
    equity_curve: List[Tuple[datetime, float]] = field(default_factory=list)
    max_drawdown_pct: float = 0.0
    sharpe: float | None = None
    sortino: float | None = None
    risk_violations: List[str] = field(default_factory=list)
    guardian_events: List[dict] = field(default_factory=list)
    execution_logs: List[BacktestExecutionLog] = field(default_factory=list)


@dataclass
class PhaseResult:
    phase: BacktestPhase
    results: List[BacktestResult] = field(default_factory=list)


# --- Serialization helpers ----------------------------------------------------
def _config_to_dict(config: BacktestConfig) -> Dict[str, Any]:
    return {
        "symbol": config.symbol,
        "timeframe": config.timeframe,
        "start": config.start.isoformat(),
        "end": config.end.isoformat(),
        "phase": config.phase.value,
        "chaos_variants": config.chaos_variants,
        "seed": config.seed,
    }


def _config_from_dict(data: Dict[str, Any]) -> BacktestConfig:
    return BacktestConfig(
        symbol=data["symbol"],
        timeframe=data["timeframe"],
        start=datetime.fromisoformat(data["start"]),
        end=datetime.fromisoformat(data["end"]),
        phase=BacktestPhase(data["phase"]),
        chaos_variants=int(data.get("chaos_variants", 0)),
        seed=data.get("seed"),
        candles=None,
    )


def _equity_curve_to_list(curve: List[Tuple[datetime, float]]) -> List[Tuple[str, float]]:
    return [(ts.isoformat(), value) for ts, value in curve]


def _equity_curve_from_list(items: List[Tuple[str, float]]) -> List[Tuple[datetime, float]]:
    return [(datetime.fromisoformat(ts), value) for ts, value in items]


def _execution_log_to_dict(log: BacktestExecutionLog) -> Dict[str, Any]:
    return {
        "bar_time": log.bar_time.isoformat(),
        "symbol": log.symbol,
        "timeframe": log.timeframe,
        "signal_id": log.signal_id,
        "side": log.side,
        "size": log.size,
        "entry_price": log.entry_price,
        "exit_price": log.exit_price,
        "pnl": log.pnl,
        "meta": log.meta,
    }


def _execution_log_from_dict(data: Dict[str, Any]) -> BacktestExecutionLog:
    return BacktestExecutionLog(
        bar_time=datetime.fromisoformat(data["bar_time"]),
        symbol=data["symbol"],
        timeframe=data["timeframe"],
        signal_id=data["signal_id"],
        side=data["side"],
        size=data["size"],
        entry_price=data["entry_price"],
        exit_price=data["exit_price"],
        pnl=data["pnl"],
        meta=data.get("meta"),
    )


def backtest_result_to_dict(result: BacktestResult, *, include_trades: bool = True, include_execution_logs: bool = True) -> Dict[str, Any]:
    """Serialize a BacktestResult for persistence/reporting."""

    payload: Dict[str, Any] = {
        "config": _config_to_dict(result.config),
        "equity_curve": _equity_curve_to_list(result.equity_curve),
        "max_drawdown_pct": result.max_drawdown_pct,
        "sharpe": result.sharpe,
        "sortino": result.sortino,
        "risk_violations": list(result.risk_violations),
        "guardian_events": list(result.guardian_events),
    }
    if include_trades:
        payload["trades"] = [trade.model_dump(mode="json") for trade in result.trades]
    else:
        payload["trades"] = []

    if include_execution_logs:
        payload["execution_logs"] = [_execution_log_to_dict(log) for log in result.execution_logs]
    else:
        payload["execution_logs"] = []
    return payload


def backtest_result_from_dict(data: Dict[str, Any]) -> BacktestResult:
    """Rehydrate a BacktestResult from serialized JSON."""

    config = _config_from_dict(data["config"])
    trades = [TradeRecord.model_validate(trade) for trade in data.get("trades", [])]
    execution_logs = [_execution_log_from_dict(item) for item in data.get("execution_logs", [])]
    return BacktestResult(
        config=config,
        trades=trades,
        equity_curve=_equity_curve_from_list(data.get("equity_curve", [])),
        max_drawdown_pct=float(data.get("max_drawdown_pct", 0.0)),
        sharpe=data.get("sharpe"),
        sortino=data.get("sortino"),
        risk_violations=list(data.get("risk_violations", [])),
        guardian_events=list(data.get("guardian_events", [])),
        execution_logs=execution_logs,
    )


def phase_result_to_dict(phase_result: PhaseResult, *, include_trades: bool = True) -> Dict[str, Any]:
    return {
        "phase": phase_result.phase.value,
        "results": [
            backtest_result_to_dict(result, include_trades=include_trades)
            for result in phase_result.results
        ],
    }


def phase_result_from_dict(data: Dict[str, Any]) -> PhaseResult:
    return PhaseResult(
        phase=BacktestPhase(data["phase"]),
        results=[backtest_result_from_dict(item) for item in data.get("results", [])],
    )


__all__ = [
    "BacktestResult",
    "PhaseResult",
    "backtest_result_to_dict",
    "backtest_result_from_dict",
    "phase_result_to_dict",
    "phase_result_from_dict",
]
