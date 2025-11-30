from __future__ import annotations

from datetime import datetime, timezone

from aura.core.features import FeatureVector
from aura.core.strategy import StrategyContext
from aura.core.types import Candle, Timeframe
from aura.engines.alpha_factory.engine import AlphaFactory
from aura.engines.alpha_factory.registry import available_strategies, create_strategy
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy


def _candle(price: float) -> Candle:
    return Candle(
        symbol="XAUUSD",
        timeframe=Timeframe.M1,
        time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        open=price,
        high=price + 1,
        low=price - 1,
        close=price,
        volume=1000.0,
    )


def test_registry_returns_known_strategy() -> None:
    assert "rsi_mean_reversion" in available_strategies()
    strat = create_strategy("rsi_mean_reversion", symbol="XAUUSD", timeframe="1m")
    assert isinstance(strat, RsiMeanReversionStrategy)


def test_alpha_factory_emits_strategy_name_in_meta() -> None:
    strategy = RsiMeanReversionStrategy(symbol="XAUUSD", timeframe="1m", rsi_oversold=60, rsi_overbought=40)
    factory = AlphaFactory([strategy])
    candle = _candle(1900)
    features = FeatureVector(timestamp=candle.time, values={"pa.rsi": 10})

    def ctx_provider(_strategy):
        return StrategyContext(
            symbol="XAUUSD",
            timeframe="1m",
            position_side="flat",
            position_size=0.0,
            equity=10000.0,
        )

    signals = factory.on_bar(candle, features, ctx_provider)
    assert len(signals) == 1
    assert signals[0].meta["strategy_name"].startswith("rsi_mean_reversion")
