from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.enums import Timeframe
from aura.core.types import Candle
from aura.engines.alpha_miner import AlphaMinerEngine
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy
from aura.engines.backtest_engine import BacktestEngine
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.risk.guardian_config import default_guardian_config
from aura.risk.risk_config import default_gold_risk_config


def _candle(ts: datetime, price: float) -> Candle:
    return Candle(
        symbol="XAUUSD",
        timeframe=Timeframe.M1,
        time=ts,
        open=Decimal(str(price)),
        high=Decimal(str(price + 0.4)),
        low=Decimal(str(price - 0.4)),
        close=Decimal(str(price)),
        volume=800.0,
    )


def _series() -> list[Candle]:
    base = datetime(2024, 2, 1, tzinfo=timezone.utc)
    prices = [2000 - i * 1.5 for i in range(30)] + [1955 + i * 2.2 for i in range(25)]
    return [_candle(base + timedelta(minutes=i), price) for i, price in enumerate(prices)]


def test_backtest_equity_curve_and_determinism() -> None:
    candles = _series()
    alpha_miner = AlphaMinerEngine()
    decoders = ProgrammaticDecoderEngine()
    strategy = RsiMeanReversionStrategy(symbol="XAUUSD", timeframe="1m")
    engine = BacktestEngine(
        alpha_miner=alpha_miner,
        programmatic_decoders=decoders,
        hold_bars=6,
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

    result_1 = engine.run(config, [strategy], risk_config, guardian_config)
    result_2 = engine.run(config, [strategy], risk_config, guardian_config)

    assert result_1.equity_curve
    assert result_1.max_drawdown_pct >= 0.0
    pnl_series_1 = [float(trade.pnl or 0) for trade in result_1.trades]
    pnl_series_2 = [float(trade.pnl or 0) for trade in result_2.trades]
    assert pnl_series_1 == pnl_series_2
    assert result_1.guardian_events is not None
