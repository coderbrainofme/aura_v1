from datetime import date, datetime, timezone

from aura.core.logging_types import BacktestExecutionLog, LiveExecutionLog
from aura.engines.reconciliation import reconcile_day


def _ts(hour: int) -> datetime:
    return datetime(2024, 1, 1, hour, tzinfo=timezone.utc)


def test_reconcile_day_reports_missing_trades() -> None:
    live_logs = [
        LiveExecutionLog(
            bar_time=_ts(9),
            symbol="XAUUSD",
            timeframe="1m",
            features_hash="hash1",
            signal_id="sig-1",
            order_id="ord-1",
            side="long",
            size=1.0,
            entry_price=2000.0,
            exit_price=2005.0,
            pnl=5.0,
            latency_ms=10.0,
            slippage_bps=1.0,
        ),
        LiveExecutionLog(
            bar_time=_ts(10),
            symbol="XAUUSD",
            timeframe="1m",
            features_hash="hash2",
            signal_id="sig-2",
            order_id="ord-2",
            side="short",
            size=1.0,
            entry_price=2010.0,
            exit_price=2000.0,
            pnl=10.0,
            latency_ms=8.0,
            slippage_bps=0.5,
        ),
    ]

    backtest_logs = [
        BacktestExecutionLog(
            bar_time=_ts(9),
            symbol="XAUUSD",
            timeframe="1m",
            signal_id="sig-1",
            side="long",
            size=1.0,
            entry_price=1999.0,
            exit_price=2005.0,
            pnl=6.0,
        ),
        BacktestExecutionLog(
            bar_time=_ts(10),
            symbol="XAUUSD",
            timeframe="1m",
            signal_id="sig-2",
            side="short",
            size=1.0,
            entry_price=2011.0,
            exit_price=2004.0,
            pnl=7.0,
        ),
        BacktestExecutionLog(
            bar_time=_ts(11),
            symbol="XAUUSD",
            timeframe="1m",
            signal_id="sig-3",
            side="long",
            size=1.0,
            entry_price=1990.0,
            exit_price=1993.0,
            pnl=3.0,
        ),
    ]

    report = reconcile_day(
        symbol="XAUUSD",
        timeframe="1m",
        trade_date=date(2024, 1, 1),
        live_logs=live_logs,
        backtest_logs=backtest_logs,
    )

    assert report["match_rate"] < 1.0
    assert len(report["missing_live_trades"]) == 1
    assert report["missing_backtest_trades"] == []
    assert abs(report["pnl_diff"]) > 0
