from datetime import datetime, timezone, timedelta
from decimal import Decimal
from pathlib import Path

from aura.core.types import Candle, Timeframe
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine, DecoderProfile


def build_candle(ts: datetime, close: float) -> Candle:
    price = Decimal(str(close))
    return Candle(
        symbol="XAUUSD",
        timeframe=Timeframe.H1,
        time=ts,
        open=price,
        high=price + Decimal("1"),
        low=price - Decimal("1"),
        close=price,
        volume=1.0,
    )


def test_run_batch_returns_feature_vectors():
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    candles = [build_candle(start + timedelta(minutes=15 * i), 100 + i) for i in range(5)]
    engine = ProgrammaticDecoderEngine()

    vectors = engine.run_batch(candles)

    assert len(vectors) == len(candles)
    last = vectors[-1]
    assert "pa.rsi" in last.values
    assert "time.session" in last.values
    assert last.timestamp == candles[-1].time


def test_generate_features_matches_last_vector():
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    candles = [build_candle(start + timedelta(minutes=15 * i), 100 + i) for i in range(3)]
    engine = ProgrammaticDecoderEngine()

    features = engine.generate_features(candles)

    assert "pa.rsi" in features
    assert "time.day_of_week" in features


def test_decoder_profile_from_yaml(tmp_path: Path):
    profile_yaml = tmp_path / "profile.yaml"
    profile_yaml.write_text(
        "default:\n"
        "  rsi_period: 7\n"
        "  atr_period: 10\n"
        "  ema_fast: 8\n"
        "  ema_slow: 21\n"
    )
    profile = DecoderProfile.from_yaml(profile_yaml)
    engine = ProgrammaticDecoderEngine(profile=profile)

    assert engine.profile.rsi_period == 7
    assert engine.profile.ema_fast == 8


def test_richer_feature_keys_present():
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    candles = [build_candle(start + timedelta(minutes=5 * i), 100 + i) for i in range(60)]
    engine = ProgrammaticDecoderEngine()
    feats = engine.generate_features(candles)

    assert "pa.ema_fast" in feats
    assert "pa.vwap" in feats
    assert "ict.fvg_high" in feats
    assert "time.session_killzone" in feats
