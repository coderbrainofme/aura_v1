"""Cerberus Data Guard implementation with config-driven thresholds."""
from __future__ import annotations

from datetime import datetime
from typing import Any, List, Optional, Tuple

from aura.core.config import CerberusConfig, CerberusThresholds, get_settings
from aura.core.enums import Timeframe
from aura.core.time_utils import ensure_utc, timeframe_to_timedelta
from aura.data.cerberus_validation import ValidationIssue, ValidationResult

Mode = str  # "research" | "strict" | "live"
DEFAULT_SYMBOL = "UNKNOWN"
DEFAULT_TIMEFRAME = "UNKNOWN"

_DEFAULT_GUARD: Optional["CerberusGuard"] = None


class CerberusGuard:
    """Validate OHLCV sequences with configurable thresholds."""

    def __init__(self, config: CerberusConfig):
        self.config = config

    def validate(
        self,
        symbol: str,
        timeframe: str,
        candles: List[Any],
        *,
        mode: Mode = "research",
    ) -> Tuple[List[Any], ValidationResult]:
        thresholds = self.config.thresholds_for(symbol, timeframe)
        return _validate_impl(candles, symbol, timeframe, thresholds, mode)


def validate_candles(
    candles: List[Any],
    *,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
    mode: Mode = "research",
) -> ValidationResult:
    """Validate candles and return only the report."""
    _, result = validate_and_clean(candles, symbol=symbol, timeframe=timeframe, mode=mode)
    return result


def validate_and_clean(
    candles: List[Any],
    *,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
    mode: Mode = "research",
) -> Tuple[List[Any], ValidationResult]:
    """Validate candles; return (cleaned_candles, ValidationResult)."""
    if not candles:
        empty_result = ValidationResult(
            symbol=symbol or DEFAULT_SYMBOL,
            timeframe=(timeframe or DEFAULT_TIMEFRAME),
        )
        return [], empty_result
    inferred_symbol = symbol or getattr(candles[0], "symbol", DEFAULT_SYMBOL)
    tf = getattr(candles[0], "timeframe", timeframe)
    inferred_timeframe = tf.value if isinstance(tf, Timeframe) else (tf or DEFAULT_TIMEFRAME)
    guard = _get_default_guard()
    return guard.validate(inferred_symbol, inferred_timeframe, candles, mode=mode)


def raise_if_critical(result: ValidationResult) -> None:
    """Raise if any validation errors exist."""
    if result.quarantined:
        summary = result.summary()
        raise ValueError(f"Cerberus detected critical issues: {summary}")


def _get_default_guard() -> CerberusGuard:
    global _DEFAULT_GUARD
    if _DEFAULT_GUARD is None:
        settings = get_settings()
        _DEFAULT_GUARD = CerberusGuard(settings.cerberus)
    return _DEFAULT_GUARD


def _validate_impl(
    candles: List[Any],
    symbol: str,
    timeframe: str,
    thresholds: CerberusThresholds,
    mode: Mode,
) -> Tuple[List[Any], ValidationResult]:
    result = ValidationResult(symbol=symbol, timeframe=timeframe)
    if not candles:
        return [], result

    tf_enum = getattr(candles[0], "timeframe", None)
    expected_delta = timeframe_to_timedelta(tf_enum) if tf_enum is not None else None
    cleaned: List[Any] = []
    prev_candle = None
    prev_close = None

    for idx, raw_candle in enumerate(candles):
        ts = ensure_utc(getattr(raw_candle, "time"))
        open_ = getattr(raw_candle, "open", None)
        high = getattr(raw_candle, "high", None)
        low = getattr(raw_candle, "low", None)
        close = getattr(raw_candle, "close", None)
        volume = getattr(raw_candle, "volume", None)

        if prev_candle is not None:
            prev_ts = getattr(prev_candle, "time")
            if ts == prev_ts:
                _add_issue(
                    result,
                    "TEMPORAL_DUPLICATE",
                    "error",
                    f"Duplicate timestamp {ts} at index {idx}; keeping latest values.",
                    idx,
                    ts,
                    mode=mode,
                    allow_downgrade=False,
                )
                cleaned[-1] = raw_candle
                prev_close = close
                prev_candle = raw_candle
                continue
            if ts < prev_ts:
                _add_issue(
                    result,
                    "NON_MONOTONIC_TIME",
                    "error",
                    f"Timestamps not strictly increasing at index {idx}",
                    idx,
                    ts,
                    mode=mode,
                    allow_downgrade=False,
                )
                continue

            if expected_delta is not None:
                gap = ts - prev_ts
                if gap > expected_delta:
                    level = "error" if gap > expected_delta * thresholds.max_gap_multiplier else "warning"
                    _add_issue(
                        result,
                        "TIME_GAP",
                        level,
                        f"Gap detected: {gap} between {prev_ts} and {ts}",
                        idx,
                        ts,
                        extra={"gap": gap.total_seconds(), "expected": expected_delta.total_seconds()},
                        mode=mode,
                        allow_downgrade=True,
                    )

        if low is not None and high is not None and float(high) < float(low):
            _add_issue(
                result,
                "HIGH_LT_LOW",
                "error",
                f"High below low at index {idx}",
                idx,
                ts,
                mode=mode,
                allow_downgrade=False,
            )
            continue

        if any(val is None for val in (open_, high, low, close)):
            _add_issue(
                result,
                "MISSING_PRICE",
                "error",
                f"Missing price field at index {idx}",
                idx,
                ts,
                mode=mode,
                allow_downgrade=False,
            )
            continue

        if any(float(val) <= 0 for val in (open_, high, low, close)):
            _add_issue(
                result,
                "NON_POSITIVE_PRICE",
                "error",
                f"Non-positive price detected at index {idx}",
                idx,
                ts,
                mode=mode,
                allow_downgrade=False,
            )
            continue

        if float(open_) > float(high) or float(open_) < float(low) or float(close) > float(high) or float(close) < float(low):
            _add_issue(
                result,
                "PRICE_OHLC_INCONSISTENT",
                "error",
                f"Open/Close outside High/Low at index {idx}",
                idx,
                ts,
                mode=mode,
                allow_downgrade=False,
            )
            continue

        if volume is None:
            _add_issue(
                result,
                "MISSING_VOLUME",
                "error",
                f"Volume missing at index {idx}",
                idx,
                ts,
                mode=mode,
                allow_downgrade=False,
            )
            continue

        if float(volume) < 0:
            _add_issue(
                result,
                "NEGATIVE_VOLUME",
                "error",
                f"Negative volume at index {idx}",
                idx,
                ts,
                mode=mode,
                allow_downgrade=False,
            )
            continue

        if prev_close not in (None, 0):
            ret = (float(close) - float(prev_close)) / float(prev_close)
            abs_ret = abs(ret)
            if abs_ret >= thresholds.price_outlier_error:
                _add_issue(
                    result,
                    "PRICE_OUTLIER",
                    "error",
                    f"Return {ret:.4f} exceeds error threshold {thresholds.price_outlier_error}",
                    idx,
                    ts,
                    extra={"return": ret},
                    mode=mode,
                    allow_downgrade=True,
                )
            elif abs_ret >= thresholds.price_outlier_warning:
                _add_issue(
                    result,
                    "PRICE_OUTLIER",
                    "warning",
                    f"Return {ret:.4f} exceeds warning threshold {thresholds.price_outlier_warning}",
                    idx,
                    ts,
                    extra={"return": ret},
                    mode=mode,
                    allow_downgrade=True,
                )

        cleaned.append(raw_candle)
        prev_candle = raw_candle
        prev_close = close

    return cleaned, result


def _add_issue(
    result: ValidationResult,
    issue_type: str,
    severity: str,
    message: str,
    index: Optional[int],
    timestamp: datetime,
    *,
    extra: Optional[dict] = None,
    mode: Mode,
    allow_downgrade: bool,
) -> None:
    final_severity = _severity(severity, mode, allow_downgrade)
    issue = ValidationIssue(
        issue_type=issue_type,
        severity=final_severity.upper(),
        message=message,
        index=index,
        timestamp=timestamp,
        extra=extra or {},
    )
    result.add_issue(issue)


def _severity(base: str, mode: Mode, allow_downgrade: bool) -> str:
    if base.lower() == "error" and allow_downgrade and mode == "research":
        return "warning"
    return base.lower()


__all__ = [
    "CerberusGuard",
    "validate_candles",
    "validate_and_clean",
    "raise_if_critical",
]
