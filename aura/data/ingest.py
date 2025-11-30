"""ATLAS Ingestion v1: file-based OHLCV loaders."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any, List
from datetime import datetime, timedelta # Import datetime and timedelta

import pandas as pd

try:
    from aura.core.types import Candle
except Exception:  # pragma: no cover - fallback if types not yet populated
    Candle = None  # type: ignore

try:
    from aura.core.enums import Timeframe
except Exception:  # pragma: no cover
    Timeframe = Any  # type: ignore

from aura.core.time_utils import ensure_utc


REQUIRED_COLUMNS = {"timestamp", "open", "high", "low", "close", "volume"}


def load_ohlcv_csv(path: Path, symbol: str, timeframe: Timeframe) -> List[Any]:
    """Load OHLCV candles from a CSV file.

    - Assumes no header and whitespace-separated columns: date, time, open, high,
      low, close, volume.
    - Reads line-by-line to avoid pandas engine inference issues that can corrupt
      columns in some CSV variations (e.g., mixed tabs/spaces or odd line endings).
    - Timestamps are parsed as UTC and sorted ascending with duplicates dropped.
    - Returns a list of Candle domain objects.
    """
    records: List[dict[str, Any]] = []
    with path.open("r") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 7:
                raise ValueError(f"Line {line_no} in {path} has {len(parts)} fields; expected 7.")
            try:
                date_str, time_str, o, h, l, c, v = parts
                records.append(
                    {
                        "date": date_str,
                        "time": time_str,
                        "open": float(o),
                        "high": float(h),
                        "low": float(l),
                        "close": float(c),
                        "volume": float(v),
                    }
                )
            except Exception as exc:  # pragma: no cover - guardrail for malformed rows
                raise ValueError(f"Failed to parse line {line_no} in {path}: {raw_line}") from exc

    if not records:
        raise ValueError(f"No data parsed from {path}")

    df = pd.DataFrame.from_records(records)

    parsed_timestamps = []
    for idx, row in df.iterrows():
        date_str = row["date"]
        time_str = row["time"]
        add_day = False

        if time_str == "24:00":
            time_str = "00:00"
            add_day = True
        
        combined_string = f"{date_str} {time_str}"
        try:
            dt_obj = datetime.strptime(combined_string, '%Y-%m-%d %H:%M')
            if add_day:
                dt_obj += timedelta(days=1)
            parsed_timestamps.append(dt_obj)
        except ValueError as e:
            raise ValueError(f"Failed to parse datetime string '{combined_string}' on row {idx}: {e}") from e

    df["timestamp"] = parsed_timestamps # Assign the list of datetime objects

    df = df.dropna(subset=["timestamp"])
    if df.empty:
        raise ValueError(f"No valid timestamp rows parsed from {path}")

    columns = set(df.columns)
    missing = REQUIRED_COLUMNS - columns
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    df["timestamp"] = df["timestamp"].dt.tz_localize('UTC') # Ensure timezone is set to UTC
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")

    candles = []
    for row in df.itertuples(index=False):
        candle = _build_candle(
            time=ensure_utc(row.timestamp.to_pydatetime()),
            open=row.open,
            high=row.high,
            low=row.low,
            close=row.close,
            volume=row.volume,
            symbol=symbol,
            timeframe=timeframe,
        )
        candles.append(candle)
    return candles


def load_ohlcv_folder(root: Path, symbol: str, timeframe: Timeframe, pattern: str = "*.csv") -> List[Any]:
    """Load and concatenate OHLCV candles from all matching files in a folder."""
    candles: List[Any] = []
    for file_path in sorted(root.glob(pattern)):
        candles.extend(load_ohlcv_csv(file_path, symbol=symbol, timeframe=timeframe))
    return candles


def _build_candle(
    *,
    time,
    open,
    high,
    low,
    close,
    volume,
    symbol: str,
    timeframe: Timeframe,
) -> Any:
    if Candle is None:
        raise ImportError("Candle model not available. Ensure aura.core.types is populated.")

    def dec(value: Any) -> Decimal:
        return Decimal(str(value))

    return Candle(  # type: ignore[call-arg]
        time=time,
        open=dec(open),
        high=dec(high),
        low=dec(low),
        close=dec(close),
        volume=dec(volume),
        symbol=symbol,
        timeframe=timeframe,
    )


__all__ = ["load_ohlcv_csv", "load_ohlcv_folder"]