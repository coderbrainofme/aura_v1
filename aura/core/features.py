"""Feature schema definitions for decoder outputs."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List


@dataclass(frozen=True)
class FeatureDef:
    """Static definition of a feature."""

    name: str
    dtype: str
    description: str
    lookback_bars: int = 0


@dataclass
class FeatureVector:
    """Container for feature values at a given timestamp."""

    timestamp: datetime
    values: Dict[str, object] = field(default_factory=dict)


class FeatureSchema:
    """Schema describing available features."""

    def __init__(self, features: List[FeatureDef]):
        self.features = features
        self._feature_map = {f.name: f for f in features}

    def names(self) -> List[str]:
        return list(self._feature_map.keys())

    def get(self, name: str) -> FeatureDef | None:
        return self._feature_map.get(name)


def _feature_defs(names: List[str], description: str, dtype: str = "float") -> List[FeatureDef]:
    return [FeatureDef(name=n, dtype=dtype, description=description) for n in names]


PA_FEATURES = [
    "pa.rsi",
    "pa.atr",
    "pa.true_range",
    "pa.gap_size",
    "pa.ema_fast",
    "pa.ema_slow",
    "pa.ema_trend_up",
    "pa.body_range_ratio",
    "pa.realized_volatility",
    "pa.range_compression_20",
    "pa.relative_volume",
    "pa.vwap",
    "pa.vwap_deviation",
    "pa.candle_size_vs_atr",
    "pa.open_pos_in_range",
    "pa.close_pos_in_range",
    "pa.upper_shadow_ratio",
    "pa.lower_shadow_ratio",
    "pa.gap_up",
    "pa.gap_down",
    "pa.consecutive_bullish_candles",
    "pa.consecutive_bearish_candles",
    "pa.bullish_engulfing",
    "pa.bearish_engulfing",
    "pa.bullish_pin_bar",
    "pa.bearish_pin_bar",
    "pa.inside_bar",
    "pa.outside_bar",
    "pa.high_fractal",
    "pa.low_fractal",
    "pa.swing_high",
    "pa.swing_low",
    "pa.volatility_squeeze",
    "pa.avg_candle_range",
    "pa.momentum_10_period",
    "pa.volume_change",
]

ICT_FEATURES = [
    "ict.fvg_bullish",
    "ict.fvg_bearish",
    "ict.fvg_size",
    "ict.fvg_high",
    "ict.fvg_low",
    "ict.fvg_displacement_vs_atr",
    "ict.fvg_age_bars",
    "ict.prev_fvg_filled",
    "ict.bullish_liquidity_sweep",
    "ict.bearish_liquidity_sweep",
    "ict.prev_day_high",
    "ict.prev_day_low",
    "ict.prev_week_high",
    "ict.prev_week_low",
    "ict.premium_discount",
    "ict.bullish_mss",
    "ict.bearish_mss",
    "ict.hh",
    "ict.hl",
    "ict.lh",
    "ict.ll",
    "ict.displacement_vs_atr",
    "ict.dist_to_pdh",
    "ict.dist_to_pdl",
    "ict.bullish_breaker",
    "ict.bearish_breaker",
    "ict.bullish_order_block",
    "ict.bearish_order_block",
]

WYCKOFF_FEATURES = [
    "wyckoff.high_vol_up_bar",
    "wyckoff.high_vol_down_bar",
    "wyckoff.low_vol_test",
    "wyckoff.accumulation_phase",
    "wyckoff.distribution_phase",
    "wyckoff.spring",
    "wyckoff.upthrust",
    "wyckoff.sos",
    "wyckoff.sow",
    "wyckoff.effort_vs_result",
    "wyckoff.volume_spike",
]

SESSION_FEATURES = [
    "time.hour",
    "time.day_of_week",
    "time.minutes_since_session_open",
    "time.minutes_to_next_session",
    "time.minutes_to_session_end",
    "time.day_of_month",
    "time.week_of_year",
    "time.month_of_year",
    "time.quarter_of_year",
    "time.is_trading_hour",
    "time.is_trading_day",
    "time.session_killzone",
    "time.is_killzone",
    "time.session_overlap",
]

_BASE_FEATURES = (
    _feature_defs(PA_FEATURES, "Price action feature")
    + [FeatureDef("pa.candle_type", dtype="str", description="Candle classification")]
    + _feature_defs(ICT_FEATURES, "ICT feature")
    + _feature_defs(WYCKOFF_FEATURES, "Wyckoff feature")
    + _feature_defs(SESSION_FEATURES, "Session/time feature")
    + [FeatureDef("time.session", dtype="str", description="Session label")]
)

BASE_V1_SCHEMA = FeatureSchema(list(_BASE_FEATURES))


__all__ = [
    "FeatureDef",
    "FeatureSchema",
    "FeatureVector",
    "BASE_V1_SCHEMA",
]
