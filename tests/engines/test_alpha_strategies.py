from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from aura.core.features import FeatureVector
from aura.core.strategy import StrategyContext
from aura.core.types import Candle, Timeframe
from aura.engines.alpha_factory.rules.ict_liquidity_fvg import IctLiquiditySweepStrategy
from aura.engines.alpha_factory.rules.session_open_scalper import SessionOpenScalperStrategy
from aura.engines.alpha_factory.rules.trend_pullback import TrendPullbackStrategy
from aura.engines.alpha_factory.rules.wyckoff_spring_upthrust import (
    WyckoffSpringUpthrustStrategy,
)


def _candle(price: float = 1900.0) -> Candle:
    ts = datetime(2024, 1, 1, 9, 0, tzinfo=timezone.utc)
    return Candle(
        symbol="XAUUSD",
        timeframe=Timeframe.M1,
        time=ts,
        open=Decimal(str(price)),
        high=Decimal(str(price + 1)),
        low=Decimal(str(price - 1)),
        close=Decimal(str(price)),
        volume=1000.0,
    )


def _context() -> StrategyContext:
    return StrategyContext(
        symbol="XAUUSD",
        timeframe="1m",
        position_side="flat",
        position_size=0.0,
        equity=10000.0,
    )


def test_ict_liquidity_strategy_emits_signal() -> None:
    candle = _candle()
    features = FeatureVector(
        timestamp=candle.time,
        values={
            "ict.bullish_liquidity_sweep": True,
            "ict.fvg_bullish": True,
            "ict.displacement_vs_atr": 2.0,
            "ict.fvg_size": 1.2,
            "pa.atr": 0.5,
        },
    )
    strat = IctLiquiditySweepStrategy(symbol="XAUUSD", timeframe="1m")
    signal = strat.on_bar(candle, features, _context())
    assert signal is not None
    assert signal.side == "long"
    assert "ict_liquidity_fvg" in (signal.reason or "")


def test_wyckoff_strategy_detects_spring() -> None:
    candle = _candle()
    features = FeatureVector(
        timestamp=candle.time,
        values={
            "wyckoff.accumulation_phase": True,
            "wyckoff.low_vol_test": True,
            "pa.bullish_pin_bar": True,
            "wyckoff.sos": True,
            "pa.volume_change": 0.5,
        },
    )
    strat = WyckoffSpringUpthrustStrategy(symbol="XAUUSD", timeframe="1m")
    signal = strat.on_bar(candle, features, _context())
    assert signal is not None
    assert signal.side == "long"
    assert signal.reason and "spring" in signal.reason


def test_trend_pullback_strategy_triggers_in_trend() -> None:
    candle = _candle(1910)
    features = FeatureVector(
        timestamp=candle.time,
        values={
            "pa.momentum_10_period": 1.5,
            "pa.close_pos_in_range": 0.2,
            "pa.realized_volatility": 0.3,
        },
    )
    strat = TrendPullbackStrategy(symbol="XAUUSD", timeframe="1m", trend_threshold=0.5)
    signal = strat.on_bar(candle, features, _context())
    assert signal is not None
    assert signal.side == "long"
    assert "trend_pullback" in (signal.reason or "")


def test_session_scalper_requires_session_window() -> None:
    candle = _candle()
    features = FeatureVector(
        timestamp=candle.time,
        values={
            "time.session": "LONDON",
            "time.minutes_since_session_open": 15,
            "pa.candle_size_vs_atr": 1.5,
            "pa.rsi": 30.0,
        },
    )
    strat = SessionOpenScalperStrategy(symbol="XAUUSD", timeframe="1m", session="LONDON")
    signal = strat.on_bar(candle, features, _context())
    assert signal is not None
    assert signal.side == "long"
    assert "session" in (signal.reason or "")
