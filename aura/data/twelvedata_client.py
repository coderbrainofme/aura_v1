"""Thin TwelveData HTTP client for future online ingestion.

This stays light: one class with a single OHLCV fetch helper that returns a
DataFrame ready for ATLAS ingestion. Network calls are optional and guarded so
the rest of the system remains offline-friendly by default.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

try:
    import requests
except ImportError:  # pragma: no cover - optional dependency
    requests = None  # type: ignore

from aura.core.config import get_settings


class TwelveDataClient:
    """Minimal TwelveData REST client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> None:
        settings = get_settings().twelvedata
        self.api_key = api_key or settings.api_key
        self.base_url = base_url or settings.base_url
        self.timeout_seconds = timeout_seconds or settings.timeout_seconds

    def fetch_ohlcv(
        self,
        symbol: Optional[str] = None,
        interval: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        outputsize: int = 5000,
    ) -> pd.DataFrame:
        """Fetch OHLCV bars from TwelveData and return as DataFrame.

        Parameters mirror TwelveData fields; symbol/interval default to settings.
        """
        if requests is None:
            raise ImportError("requests is required for TwelveDataClient; pip install requests")
        symbol = symbol or get_settings().twelvedata.default_symbol
        interval = interval or get_settings().twelvedata.default_interval

        params: Dict[str, Any] = {
            "symbol": symbol,
            "interval": interval,
            "apikey": self.api_key,
            "outputsize": outputsize,
            "format": "JSON",
        }
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date

        url = f"{self.base_url}/time_series"
        resp = requests.get(url, params=params, timeout=self.timeout_seconds)
        resp.raise_for_status()
        data = resp.json()

        if "status" in data and data["status"] == "error":
            message = data.get("message", "Unknown TwelveData error")
            raise ValueError(f"TwelveData error: {message}")

        values = data.get("values", [])
        if not values:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

        df = pd.DataFrame(values)
        df["time"] = pd.to_datetime(df["datetime"], utc=True)
        df = df.rename(columns={"open": "open", "high": "high", "low": "low", "close": "close"})
        if "volume" not in df.columns:
            df["volume"] = pd.NA
        df = df[["time", "open", "high", "low", "close", "volume"]]
        df = df.sort_values("time")
        # Ensure numeric
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["open", "high", "low", "close"])
        return df


__all__ = ["TwelveDataClient"]
