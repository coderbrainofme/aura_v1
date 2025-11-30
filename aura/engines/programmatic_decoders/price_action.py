"""Price action feature computations."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from aura.engines.programmatic_decoders.profiles import DecoderProfile


def compute_price_action_features(
    df: pd.DataFrame,
    profile: DecoderProfile,
) -> Dict[str, float]:
    features: Dict[str, float] = {}
    if df.empty:
        return features

    rsi_period = profile.rsi_period
    atr_period = profile.atr_period

    # RSI
    if len(df) > rsi_period:
        delta = df["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=rsi_period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        features["pa.rsi"] = rsi.iloc[-1]
    else:
        features["pa.rsi"] = np.nan

    # ATR
    if len(df) > atr_period:
        high_low = df["high"] - df["low"]
        high_prev_close = abs(df["high"] - df["close"].shift())
        low_prev_close = abs(df["low"] - df["close"].shift())
        tr = pd.DataFrame([high_low, high_prev_close, low_prev_close]).max()
        atr = tr.ewm(span=atr_period, adjust=False).mean()
        features["pa.atr"] = atr.iloc[-1]
    else:
        features["pa.atr"] = np.nan

    # EMAs (fast/slow)
    if len(df) >= 5:
        ema_fast = df["close"].ewm(span=profile.ema_fast, adjust=False).mean()
        ema_slow = df["close"].ewm(span=profile.ema_slow, adjust=False).mean()
        features["pa.ema_fast"] = float(ema_fast.iloc[-1])
        features["pa.ema_slow"] = float(ema_slow.iloc[-1])
        features["pa.ema_trend_up"] = bool(ema_fast.iloc[-1] > ema_slow.iloc[-1])
    else:
        features["pa.ema_fast"] = np.nan
        features["pa.ema_slow"] = np.nan
        features["pa.ema_trend_up"] = False

    # True range
    if len(df) >= 2:
        high_low = df["high"].iloc[-1] - df["low"].iloc[-1]
        high_prev_close = abs(df["high"].iloc[-1] - df["close"].iloc[-2])
        low_prev_close = abs(df["low"].iloc[-1] - df["close"].iloc[-2])
        features["pa.true_range"] = max(high_low, high_prev_close, low_prev_close)
        features["pa.gap_size"] = df["open"].iloc[-1] - df["close"].iloc[-2]
    else:
        features["pa.true_range"] = np.nan
        features["pa.gap_size"] = np.nan

    latest = df.iloc[-1]
    total_range = latest["high"] - latest["low"]

    # Body vs range
    if total_range > 0:
        features["pa.body_range_ratio"] = abs(latest["open"] - latest["close"]) / total_range
    else:
        features["pa.body_range_ratio"] = 0.0

    # Realized volatility
    if len(df) > 1:
        returns = np.log(df["close"] / df["close"].shift(1))
        features["pa.realized_volatility"] = returns.iloc[-atr_period:].std() * np.sqrt(252)
    else:
        features["pa.realized_volatility"] = np.nan

    # Range compression vs trailing mean
    if len(df) > profile.compression_window:
        rolling_range = (df["high"] - df["low"]).rolling(window=profile.compression_window).mean()
        curr_range = total_range
        denom = rolling_range.iloc[-1]
        features["pa.range_compression_20"] = curr_range / denom if denom and not np.isnan(denom) else np.nan
    else:
        features["pa.range_compression_20"] = np.nan

    # Relative volume vs trailing average
    if len(df) > profile.volume_window:
        avg_vol = df["volume"].rolling(window=profile.volume_window).mean().iloc[-1]
        features["pa.relative_volume"] = df["volume"].iloc[-1] / avg_vol if avg_vol else np.nan
    else:
        features["pa.relative_volume"] = np.nan

    # VWAP + deviation
    tp = (df["high"] + df["low"] + df["close"]) / 3
    cumsum_vol = df["volume"].cumsum().replace(0, np.nan)
    vwap_series = (tp * df["volume"]).cumsum() / cumsum_vol
    vwap_latest = vwap_series.iloc[-1]
    features["pa.vwap"] = float(vwap_latest) if not np.isnan(vwap_latest) else np.nan
    features["pa.vwap_deviation"] = (latest["close"] - vwap_latest) / vwap_latest if vwap_latest and not np.isnan(vwap_latest) else np.nan

    # Candle type
    if latest["close"] > latest["open"]:
        features["pa.candle_type"] = "BULLISH"
    elif latest["close"] < latest["open"]:
        features["pa.candle_type"] = "BEARISH"
    else:
        features["pa.candle_type"] = "DOJI"

    # Candle size vs ATR
    if not np.isnan(features["pa.atr"]) and features["pa.atr"] > 0:
        features["pa.candle_size_vs_atr"] = (latest["high"] - latest["low"]) / features["pa.atr"]
    else:
        features["pa.candle_size_vs_atr"] = np.nan

    if total_range > 0:
        features["pa.open_pos_in_range"] = (latest["open"] - latest["low"]) / total_range
        features["pa.close_pos_in_range"] = (latest["close"] - latest["low"]) / total_range
    else:
        features["pa.open_pos_in_range"] = np.nan
        features["pa.close_pos_in_range"] = np.nan

    body_size = abs(latest["open"] - latest["close"])
    upper_shadow = latest["high"] - max(latest["open"], latest["close"])
    lower_shadow = min(latest["open"], latest["close"]) - latest["low"]
    if body_size > 0:
        features["pa.upper_shadow_ratio"] = upper_shadow / body_size
        features["pa.lower_shadow_ratio"] = lower_shadow / body_size
    else:
        features["pa.upper_shadow_ratio"] = np.nan
        features["pa.lower_shadow_ratio"] = np.nan

    if len(df) >= 2:
        prev_close = df["close"].iloc[-2]
        current_open = df["open"].iloc[-1]
        features["pa.gap_up"] = current_open > prev_close
        features["pa.gap_down"] = current_open < prev_close
    else:
        features["pa.gap_up"] = False
        features["pa.gap_down"] = False

    # Consecutive candles
    consecutive_bullish = 0
    consecutive_bearish = 0
    for idx in range(len(df) - 1, -1, -1):
        candle = df.iloc[idx]
        if candle["close"] > candle["open"]:
            consecutive_bullish += 1
            consecutive_bearish = 0
        elif candle["close"] < candle["open"]:
            consecutive_bearish += 1
            consecutive_bullish = 0
        else:
            break
    features["pa.consecutive_bullish_candles"] = consecutive_bullish
    features["pa.consecutive_bearish_candles"] = consecutive_bearish

    # Engulfing
    if len(df) >= 2:
        prev = df.iloc[-2]
        bullish_engulf = (
            latest["close"] > latest["open"]
            and latest["close"] > prev["open"]
            and latest["open"] < prev["close"]
        )
        bearish_engulf = (
            latest["close"] < latest["open"]
            and latest["close"] < prev["open"]
            and latest["open"] > prev["close"]
        )
        features["pa.bullish_engulfing"] = bool(bullish_engulf)
        features["pa.bearish_engulfing"] = bool(bearish_engulf)
    else:
        features["pa.bullish_engulfing"] = False
        features["pa.bearish_engulfing"] = False

    # Pin bars
    if total_range > 0 and body_size / total_range < 0.3:
        bullish_pin = lower_shadow > (upper_shadow * 2) and latest["close"] > latest["open"]
        bearish_pin = upper_shadow > (lower_shadow * 2) and latest["close"] < latest["open"]
        features["pa.bullish_pin_bar"] = bool(bullish_pin)
        features["pa.bearish_pin_bar"] = bool(bearish_pin)
    else:
        features["pa.bullish_pin_bar"] = False
        features["pa.bearish_pin_bar"] = False

    if len(df) >= 2:
        prev = df.iloc[-2]
        curr = latest
        features["pa.inside_bar"] = curr["high"] < prev["high"] and curr["low"] > prev["low"]
        features["pa.outside_bar"] = curr["high"] > prev["high"] and curr["low"] < prev["low"]
    else:
        features["pa.inside_bar"] = False
        features["pa.outside_bar"] = False

    if len(df) >= 5:
        features["pa.high_fractal"] = (
            df["high"].iloc[-3] > df["high"].iloc[-5]
            and df["high"].iloc[-3] > df["high"].iloc[-4]
            and df["high"].iloc[-3] > df["high"].iloc[-2]
            and df["high"].iloc[-3] > df["high"].iloc[-1]
        )
        features["pa.low_fractal"] = (
            df["low"].iloc[-3] < df["low"].iloc[-5]
            and df["low"].iloc[-3] < df["low"].iloc[-4]
            and df["low"].iloc[-3] < df["low"].iloc[-2]
            and df["low"].iloc[-3] < df["low"].iloc[-1]
        )
    else:
        features["pa.high_fractal"] = False
        features["pa.low_fractal"] = False

    if len(df) >= 3:
        features["pa.swing_high"] = df["high"].iloc[-2] > df["high"].iloc[-3] and df["high"].iloc[-2] > df["high"].iloc[-1]
        features["pa.swing_low"] = df["low"].iloc[-2] < df["low"].iloc[-3] and df["low"].iloc[-2] < df["low"].iloc[-1]
    else:
        features["pa.swing_high"] = False
        features["pa.swing_low"] = False

    if len(df) > 20:
        rolling_std = df["close"].rolling(window=20).std()
        features["pa.volatility_squeeze"] = bool(rolling_std.iloc[-1] < rolling_std.iloc[-5:-1].min())
    else:
        features["pa.volatility_squeeze"] = False

    if len(df) > 1:
        features["pa.avg_candle_range"] = (df["high"] - df["low"]).iloc[-atr_period:].mean()
    else:
        features["pa.avg_candle_range"] = np.nan

    if len(df) > 10:
        features["pa.momentum_10_period"] = (df["close"].iloc[-1] / df["close"].iloc[-11] - 1) * 100
    else:
        features["pa.momentum_10_period"] = np.nan

    if len(df) >= 2 and df["volume"].iloc[-2] > 0:
        features["pa.volume_change"] = (df["volume"].iloc[-1] - df["volume"].iloc[-2]) / df["volume"].iloc[-2]
    else:
        features["pa.volume_change"] = np.nan

    return features
