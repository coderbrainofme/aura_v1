"""Central configuration loader for Aura_v1.

This module loads layered configuration:
1) Base values from config/settings.yaml.
2) Environment variable overrides (AURA_*).
3) Optional .env file (python-dotenv) to feed env vars.

Use `get_settings()` to access a cached Settings instance across the codebase.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, TYPE_CHECKING

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from aura.core.types import Candle


class BacktestSettings(BaseModel):
    """Lightweight backtest defaults for v1."""

    default_symbol: str = "XAUUSD"
    default_timeframes: List[str] = Field(default_factory=lambda: ["1h", "15m"])


class BacktestPhase(Enum):
    DISCOVERY = "discovery"
    CLINICAL = "clinical"


@dataclass
class BacktestConfig:
    symbol: str
    timeframe: str
    start: datetime
    end: datetime
    phase: BacktestPhase
    chaos_variants: int = 0
    seed: Optional[int] = None
    candles: Sequence["Candle"] | None = None


class Paths(BaseModel):
    """Filesystem paths resolved from settings/environment."""

    data_root: Path
    raw_data_dir: Path
    processed_data_dir: Path
    log_dir: Path

    @field_validator("*", mode="before")
    @classmethod
    def _ensure_path(cls, value: str | Path) -> Path:
        return Path(value).expanduser().resolve()


class HeliosEngineSettings(BaseModel):
    """Settings for the Helios (Macro/Regime) Engine."""
    risk_on_thresholds: Dict[str, float] = Field(
        default_factory=lambda: {
            "news_sentiment": 0.5,
            "interest_rate": 0.025,
            "gdp_growth_yoy": 0.02,
            "unemployment_rate": 0.05,
        }
    )
    risk_off_thresholds: Dict[str, float] = Field(
        default_factory=lambda: {
            "news_sentiment": -0.5,
            "interest_rate": 0.04,
            "gdp_growth_yoy": 0.01,
            "unemployment_rate": 0.07,
        }
    )

class EngineSettings(BaseModel):
    """Container for all engine-specific settings."""
    helios_engine: HeliosEngineSettings = Field(default_factory=HeliosEngineSettings)


class TwelveDataSettings(BaseModel):
    """API access for TwelveData ingestion (future live/online pulls)."""
    api_key: Optional[str] = None
    base_url: str = "https://api.twelvedata.com"
    default_symbol: str = "XAU/USD"
    default_interval: str = "1h"
    timeout_seconds: int = 10


class TelegramSettings(BaseModel):
    """Telegram bot credentials for alerts/notices."""
    bot_token: Optional[str] = None
    chat_id: Optional[str] = None
    parse_mode: str = "Markdown"


class CerberusThresholds(BaseModel):
    max_gap_multiplier: int = 3
    price_outlier_warning: float = 0.1
    price_outlier_error: float = 0.2


class CerberusConfig(BaseModel):
    default: CerberusThresholds = Field(default_factory=CerberusThresholds)
    overrides: Dict[str, CerberusThresholds] = Field(default_factory=dict)

    def thresholds_for(self, symbol: str, timeframe: str) -> CerberusThresholds:
        key = f"{symbol.upper()}_{timeframe}"
        return self.overrides.get(key, self.default)


class Settings(BaseModel):
    """Top-level settings model for Aura_v1."""

    model_config = ConfigDict(validate_assignment=True)

    env: str = "dev"
    project_name: str = "Aura_v1"
    paths: Paths
    backtest: BacktestSettings
    engines: EngineSettings = Field(default_factory=EngineSettings)
    twelvedata: TwelveDataSettings = Field(default_factory=TwelveDataSettings)
    telegram: TelegramSettings = Field(default_factory=TelegramSettings)
    cerberus: CerberusConfig = Field(default_factory=CerberusConfig)

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "Settings":
        """Load settings from YAML with environment overrides."""
        load_dotenv(override=False)
        base = _load_yaml(yaml_path)
        merged = _apply_env_overrides(base)
        cerberus_path = yaml_path.parent / "cerberus.yaml"
        if cerberus_path.exists():
            merged["cerberus"] = _load_yaml(cerberus_path).get("cerberus", {})
        else:
            merged.setdefault("cerberus", {})
        return cls.model_validate(merged)


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Settings file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _apply_env_overrides(data: dict) -> dict:
    """Overlay selected environment variables on top of YAML data."""
    env = _get_env("AURA_ENV")
    data_root = _get_env("AURA_DATA_ROOT")
    log_dir = _get_env("AURA_LOG_DIR")
    td_api_key = _get_env("TWELVEDATA_API_KEY")
    td_base_url = _get_env("TWELVEDATA_BASE_URL")
    td_default_symbol = _get_env("TWELVEDATA_DEFAULT_SYMBOL")
    td_default_interval = _get_env("TWELVEDATA_DEFAULT_INTERVAL")
    td_timeout = _get_env("TWELVEDATA_TIMEOUT_SECONDS")
    telegram_bot_token = _get_env("TELEGRAM_BOT_TOKEN")
    telegram_chat_id = _get_env("TELEGRAM_CHAT_ID")
    telegram_parse_mode = _get_env("TELEGRAM_PARSE_MODE")

    if env:
        data["env"] = env

    paths = data.get("paths", {}) or {}
    if data_root:
        root_path = Path(data_root)
        paths.setdefault("raw_data_dir", root_path / "raw")
        paths.setdefault("processed_data_dir", root_path / "processed")
        paths["data_root"] = root_path
    if log_dir:
        paths["log_dir"] = log_dir

    data["paths"] = paths

    twelvedata = data.get("twelvedata", {}) or {}
    if td_api_key:
        twelvedata["api_key"] = td_api_key
    if td_base_url:
        twelvedata["base_url"] = td_base_url
    if td_default_symbol:
        twelvedata["default_symbol"] = td_default_symbol
    if td_default_interval:
        twelvedata["default_interval"] = td_default_interval
    if td_timeout:
        try:
            twelvedata["timeout_seconds"] = int(td_timeout)
        except ValueError:
            twelvedata["timeout_seconds"] = td_timeout
    data["twelvedata"] = twelvedata or data.get("twelvedata", {})

    telegram = data.get("telegram", {}) or {}
    if telegram_bot_token:
        telegram["bot_token"] = telegram_bot_token
    if telegram_chat_id:
        telegram["chat_id"] = telegram_chat_id
    if telegram_parse_mode:
        telegram["parse_mode"] = telegram_parse_mode
    data["telegram"] = telegram or data.get("telegram", {})
    return data


def _get_env(key: str) -> Optional[str]:
    import os

    return os.getenv(key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance for the process."""
    root = Path(__file__).resolve().parents[2]
    settings_path = root / "config" / "settings.yaml"
    return Settings.from_yaml(settings_path)


__all__ = [
    "Settings",
    "BacktestSettings",
    "Paths",
    "HeliosEngineSettings",
    "EngineSettings",
    "TwelveDataSettings",
    "TelegramSettings",
    "CerberusConfig",
    "CerberusThresholds",
    "get_settings",
]
