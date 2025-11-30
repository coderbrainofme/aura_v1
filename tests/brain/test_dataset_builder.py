from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

from aura.brain.dataset_builder import BrainDatasetBuilder
from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.results import BacktestResult
from aura.core.types import OrderStatus, Side, Timeframe, TradeRecord


def _make_trade() -> TradeRecord:
    entry_time = datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc)
    exit_time = entry_time + timedelta(minutes=5)
    return TradeRecord(
        signal_id=uuid4(),
        symbol="XAUUSD",
        side=Side.LONG,
        status=OrderStatus.CLOSED,
        size=1.0,
        entry_price=Decimal("1900.0"),
        exit_price=Decimal("1900.5"),
        pnl=Decimal("50.0"),
        fee=Decimal("0"),
        slippage_cost=Decimal("0"),
        notional_entry=Decimal("1900.0"),
        notional_exit=Decimal("1900.5"),
        bar_time=entry_time,
        entry_time=entry_time,
        exit_time=exit_time,
        timeframe=Timeframe.M1,
        context={
            "features": {
                "pa.rsi": 28.0,
                "pa.atr": 1.2,
                "time.session": "LONDON",
            },
            "strategy_name": "rsi_mean_reversion",
            "guardian_state": "normal",
            "guardian_consecutive_losses": 0,
            "guardian_size_multiplier": 1.0,
            "portfolio": {
                "equity": 10000.0,
                "current_drawdown_pct": 1.5,
                "open_positions": 1,
                "max_equity": 10500.0,
            },
            "risk": {"risk_per_trade_cash": 50.0},
            "signal": {
                "confidence": 0.8,
                "reason": "test",
            },
        },
    )


def test_builder_extracts_features_and_targets() -> None:
    trade = _make_trade()
    config = BacktestConfig(
        symbol="XAUUSD",
        timeframe=Timeframe.M1.value,
        start=trade.entry_time,
        end=trade.exit_time,
        phase=BacktestPhase.DISCOVERY,
        candles=None,
    )
    result = BacktestResult(config=config, trades=[trade])
    builder = BrainDatasetBuilder(feature_keys=["pa.rsi", "time.session"])
    rows = builder.rows_from_results([result], split_label="discovery")
    assert rows, "Builder did not yield any rows"
    row = rows[0]
    assert row["win_flag"] == 1
    assert row["feat__pa.rsi"] == 28.0
    assert row["feat__time.session"] == "LONDON"
    assert row["strategy_name"] == "rsi_mean_reversion"
    assert row["guardian_state"] == "normal"
