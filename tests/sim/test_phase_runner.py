from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.enums import Timeframe
from aura.core.types import Candle
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy
from aura.engines.alpha_miner import AlphaMinerEngine
from aura.engines.backtest_engine import BacktestEngine
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.risk.guardian_config import default_guardian_config
from aura.risk.risk_config import default_gold_risk_config
from aura.sim.phase_runner import PhaseRunner


def _build_candle(ts: datetime, price: float) -> Candle:
    return Candle(
        symbol="XAUUSD",
        timeframe=Timeframe.M1,
        time=ts,
        open=Decimal(str(price)),
        high=Decimal(str(price + 0.3)),
        low=Decimal(str(price - 0.3)),
        close=Decimal(str(price)),
        volume=500.0,
    )


def _sample_candles() -> list[Candle]:
    base = datetime(2024, 3, 1, tzinfo=timezone.utc)
    prices = [2000 - i * 2 for i in range(35)] + [1930 + i * 3 for i in range(35)]
    return [_build_candle(base + timedelta(minutes=i), price) for i, price in enumerate(prices)]


def test_phase_runner_discovery_returns_results() -> None:
    candles = _sample_candles()
    configs = [
        BacktestConfig(
            symbol="XAUUSD",
            timeframe=Timeframe.M1.value,
            start=candles[0].time,
            end=candles[29].time,
            phase=BacktestPhase.DISCOVERY,
            candles=candles,
        ),
        BacktestConfig(
            symbol="XAUUSD",
            timeframe=Timeframe.M1.value,
            start=candles[10].time,
            end=candles[39].time,
            phase=BacktestPhase.DISCOVERY,
            candles=candles,
        ),
    ]

    engine = BacktestEngine(
        alpha_miner=AlphaMinerEngine(),
        programmatic_decoders=ProgrammaticDecoderEngine(),
    )
    runner = PhaseRunner(engine)
    strategy = RsiMeanReversionStrategy(symbol="XAUUSD", timeframe="1m")
    risk_cfg = default_gold_risk_config()
    guardian_cfg = default_guardian_config()

    phase_result = runner.run_discovery(configs, [strategy], risk_cfg, guardian_cfg)

    assert phase_result.phase == BacktestPhase.DISCOVERY
    assert len(phase_result.results) == len(configs)
    for result in phase_result.results:
        assert result.trades
        assert result.equity_curve
