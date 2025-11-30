from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.enums import OrderStatus, Timeframe
from aura.core.types import Candle
from aura.engines.alpha_miner import AlphaMinerEngine
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy
from aura.engines.backtest_engine import BacktestEngine
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.risk.guardian_config import default_guardian_config
from aura.risk.risk_config import default_gold_risk_config


def _build_candle(ts: datetime, price: float) -> Candle:
    return Candle(
        symbol="XAUUSD",
        timeframe=Timeframe.M1,
        time=ts,
        open=Decimal(str(price)),
        high=Decimal(str(price + 0.5)),
        low=Decimal(str(price - 0.5)),
        close=Decimal(str(price)),
        volume=1000.0,
    )


def _synthetic_gold_series() -> list[Candle]:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    candles = []
    prices = [2000 - i * 2 for i in range(25)] + [1950 + i * 3 for i in range(20)]
    for idx, price in enumerate(prices):
        candles.append(_build_candle(base + timedelta(minutes=idx), price))
    return candles


def test_rsi_strategy_backtest_generates_signals_and_trades() -> None:
    candles = _synthetic_gold_series()
    alpha_miner = AlphaMinerEngine()
    decoders = ProgrammaticDecoderEngine()
    strategy = RsiMeanReversionStrategy(symbol="XAUUSD", timeframe="1m")
    engine = BacktestEngine(
        alpha_miner=alpha_miner,
        programmatic_decoders=decoders,
        hold_bars=5,
    )

    config = BacktestConfig(
        symbol="XAUUSD",
        timeframe=Timeframe.M1.value,
        start=candles[0].time,
        end=candles[-1].time,
        phase=BacktestPhase.DISCOVERY,
        candles=candles,
    )
    risk_config = default_gold_risk_config()
    guardian_config = default_guardian_config()
    result = engine.run(
        config=config,
        strategies=[strategy],
        risk_config=risk_config,
        guardian_config=guardian_config,
    )
    trades = result.trades

    assert trades, "No trades were produced by the RSI strategy."
    assert any(trade.status == OrderStatus.CLOSED for trade in trades)
    assert engine.signal_log, "Strategy did not emit any SovereignSignals."
    assert any(
        signal.reason and "rsi_mean_reversion" in signal.reason
        for signal in engine.signal_log
    ), "Signal reason missing RSI annotation."
