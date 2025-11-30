from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import List

import numpy as np

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.enums import Timeframe
from aura.core.features import FeatureVector
from aura.core.strategy import StrategyContext
from aura.core.types import Candle
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy
from aura.engines.alpha_miner import AlphaMinerEngine
from aura.engines.backtest_engine import BacktestEngine
from aura.engines.brain_advisor import BrainAdvisor
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.risk.guardian_config import default_guardian_config
from aura.risk.risk_config import default_gold_risk_config


def _build_candles() -> List[Candle]:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    candles: List[Candle] = []
    prices = [Decimal("2000") - Decimal(i * 3) for i in range(25)] + [Decimal("1925") + Decimal(i * 4) for i in range(25)]
    for idx, price in enumerate(prices):
        close = price
        candle = Candle(
            symbol="XAUUSD",
            timeframe=Timeframe.M1,
            time=base + timedelta(minutes=idx),
            open=price,
            high=price + Decimal("1.0"),
            low=price - Decimal("1.0"),
            close=close,
            volume=Decimal("1000"),
        )
        candles.append(candle)
    return candles


def test_brain_advisor_off_mode_defaults() -> None:
    advisor = BrainAdvisor(model_path=None, metadata_path=None, feature_names=["pa.rsi"], mode="off")
    fv = FeatureVector(timestamp=datetime.now(timezone.utc), values={"pa.rsi": 30.0})
    ctx = StrategyContext(symbol="XAUUSD", timeframe="1m", position_side="flat", position_size=0.0, equity=10000.0)
    result = advisor.predict(fv, ctx, "rsi")
    assert result["mode"] == "off"
    assert result["size_bias"] == 1.0
    assert result["p_win"] == 0.5


class StubBrainAdvisor:
    def __init__(self, mode: str, size_bias: float) -> None:
        self.mode = mode
        self._bias = size_bias

    def predict(self, features, context, strategy_name):
        return {"mode": self.mode, "p_win": 0.8, "size_bias": self._bias, "notes": strategy_name}


def _run_backtest_with_brain(brain) -> float:
    candles = _build_candles()
    config = BacktestConfig(
        symbol="XAUUSD",
        timeframe=Timeframe.M1.value,
        start=candles[0].time,
        end=candles[-1].time,
        phase=BacktestPhase.DISCOVERY,
        candles=candles,
    )
    engine = BacktestEngine(
        alpha_miner=AlphaMinerEngine(),
        programmatic_decoders=ProgrammaticDecoderEngine(),
        brain_advisor=brain,
    )
    result = engine.run(
        config=config,
        strategies=[RsiMeanReversionStrategy(symbol="XAUUSD", timeframe="1m")],
        risk_config=default_gold_risk_config(),
        guardian_config=default_guardian_config(),
    )
    assert result.trades, "Backtest produced no trades"
    return float(result.trades[0].size)


def test_brain_size_bias_applies_multiplier() -> None:
    baseline = _run_backtest_with_brain(brain=None)
    boosted = _run_backtest_with_brain(StubBrainAdvisor(mode="size_bias", size_bias=1.4))
    assert boosted > baseline


def test_brain_advice_mode_does_not_change_size() -> None:
    baseline = _run_backtest_with_brain(brain=None)
    advised = _run_backtest_with_brain(StubBrainAdvisor(mode="advice", size_bias=1.4))
    assert math.isclose(advised, baseline, rel_tol=1e-6)


def test_brain_advisor_json_model(tmp_path: Path) -> None:
    model_path = tmp_path / "brain.json"
    payload = {
        "weights": [0.5],
        "bias": 0.0,
        "mean": [0.0],
        "std": [1.0],
        "features": ["pa.rsi"],
    }
    model_path.write_text(json.dumps(payload), encoding="utf-8")
    advisor = BrainAdvisor(model_path=str(model_path), metadata_path=None, mode="size_bias")
    fv = FeatureVector(timestamp=datetime.now(timezone.utc), values={"pa.rsi": 10.0})
    ctx = StrategyContext(symbol="XAUUSD", timeframe="1m", position_side="flat", position_size=0.0, equity=10000.0)
    result = advisor.predict(fv, ctx, "rsi")
    assert 0.0 <= result["p_win"] <= 1.0
    assert result["size_bias"] >= 1.0
