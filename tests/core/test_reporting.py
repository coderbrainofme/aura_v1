from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.reporting import render_backtest_markdown, render_clinical_markdown, summarize_backtest, summarize_phase_result
from aura.core.results import BacktestResult, PhaseResult
from aura.core.types import OrderStatus, Side, Timeframe, TradeRecord


def _make_trade(ts: datetime, pnl: float, strategy: str) -> TradeRecord:
    return TradeRecord(
        signal_id=uuid4(),
        symbol="XAUUSD",
        side=Side.LONG,
        status=OrderStatus.CLOSED,
        size=1.0,
        entry_price=Decimal("1900"),
        exit_price=Decimal("1900.5"),
        pnl=Decimal(str(pnl)),
        fee=Decimal("0"),
        slippage_cost=Decimal("0"),
        notional_entry=Decimal("1900"),
        notional_exit=Decimal("1900.5"),
        bar_time=ts,
        entry_time=ts,
        exit_time=ts,
        timeframe=Timeframe.M1,
        context={"strategy_name": strategy},
        source="TEST",
    )


def _make_result(start: datetime, pnl_values: list[tuple[float, str]]) -> BacktestResult:
    config = BacktestConfig(
        symbol="XAUUSD",
        timeframe=Timeframe.M1.value,
        start=start,
        end=start + timedelta(days=1),
        phase=BacktestPhase.DISCOVERY,
        candles=None,
    )
    trades = [_make_trade(start + timedelta(minutes=i), pnl, strat) for i, (pnl, strat) in enumerate(pnl_values)]
    equity_curve = [
        (start, 10000.0),
        (start + timedelta(hours=1), 10000.0 + float(sum(p for p, _ in pnl_values))),
    ]
    return BacktestResult(
        config=config,
        trades=trades,
        equity_curve=equity_curve,
        max_drawdown_pct=2.5,
        sharpe=1.2,
        sortino=1.5,
        guardian_events=[{"type": "veto", "strategy_name": "rsi"}],
        risk_violations=["limit exceeded"],
    )


def test_summarize_backtest_counts_per_strategy() -> None:
    base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    result = _make_result(
        base_time,
        [
            (50.0, "rsi"),
            (-20.0, "ict"),
            (30.0, "rsi"),
        ],
    )
    summary = summarize_backtest(result)
    assert summary["overview"]["trades"] == 3
    assert summary["overview"]["total_pnl"] == 60.0
    strategies = {item["strategy"]: item for item in summary["strategies"]}
    assert strategies["rsi"]["trades"] == 2
    assert strategies["ict"]["losses"] == 1
    markdown = render_backtest_markdown(summary)
    assert "Backtest Report" in markdown
    assert "rsi" in markdown


def test_summarize_phase_result_classifies_strategies() -> None:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    result_a = _make_result(base, [(40.0, "rsi"), (10.0, "ict")])
    result_b = _make_result(base + timedelta(days=1), [(45.0, "rsi"), (-30.0, "ict")])
    phase = PhaseResult(phase=BacktestPhase.CLINICAL, results=[result_a, result_b])
    summary = summarize_phase_result(phase)
    assert summary["overall"]["variants"] == 2
    assert "rsi" in summary["strategy_classification"]
    markdown = render_clinical_markdown(summary)
    assert "Clinical Report" in markdown
    assert "Strategy Stability" in markdown
