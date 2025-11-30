from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))

import yaml

from scripts.run_gold_holdout_test import run_holdout


def _write_sample(csv_path: Path, start: datetime, bars: int = 200) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    price = 1850.0
    lines = []
    for idx in range(bars):
        ts = start + timedelta(minutes=idx)
        drift = (-1) ** idx * (3 + (idx % 4))
        open_price = price
        close_price = price + drift * 0.4
        high = max(open_price, close_price) + 0.15
        low = min(open_price, close_price) - 0.15
        volume = 600 + idx
        lines.append(
            f"{ts:%Y-%m-%d} {ts:%H:%M} {open_price:.2f} {high:.2f} {low:.2f} {close_price:.2f} {volume:.2f}"
        )
        price = close_price
    csv_path.write_text("\n".join(lines), encoding="utf-8")


def _write_brain_model(path: Path) -> None:
    payload = {
        "features": ["feature_pa_rsi"],
        "weights": [0.0],
        "bias": 0.0,
        "mean": [0.0],
        "std": [1.0],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _build_profile(tmp_path: Path, data_root: Path, model_path: Path) -> Path:
    cfg = {
        "symbol": "XAUUSD",
        "timeframe": "1m",
        "data_root": str(data_root),
        "strategies": [
            {
                "name": "rsi_mean_reversion",
                "enabled": True,
                "params": {"rsi_oversold": 38, "rsi_overbought": 62},
            }
        ],
        "risk": {
            "starting_equity": 10000,
            "risk_per_trade_pct": 0.5,
            "max_daily_drawdown_pct": 5,
            "max_open_positions": 2,
            "max_symbol_exposure_pct": 200,
            "max_total_exposure_pct": 400,
            "commission_per_trade": 1.5,
            "slippage_bps": 2.0,
        },
        "guardian": {
            "max_intraday_drawdown_pct": 5,
            "max_strategy_drawdown_pct": 10,
            "max_consecutive_losses": 4,
            "cooling_off_minutes": 60,
            "max_strategy_drawdown_pct": 8,
            "per_strategy_cooling_minutes": 90,
        },
        "discovery": [
            {
                "start": "2024-01-01T00:00:00Z",
                "end": "2024-01-01T03:00:00Z",
            }
        ],
        "clinical": [
            {
                "start": "2024-01-01T03:00:00Z",
                "end": "2024-01-01T05:00:00Z",
                "chaos_variants": 1,
            }
        ],
        "brain": {
            "enabled": True,
            "mode": "advice",
            "model_path": str(model_path),
        },
        "holdout": {
            "start": "2024-01-01T02:30:00Z",
            "end": "2024-01-01T03:30:00Z",
        },
    }
    profile_path = tmp_path / "gold_profile.yaml"
    profile_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return profile_path


def test_run_gold_holdout(tmp_path: Path) -> None:
    data_root = tmp_path / "raw"
    csv_path = data_root / "XAUUSD" / "1m.csv"
    _write_sample(csv_path, datetime(2024, 1, 1, 0, 0))
    model_path = tmp_path / "brain.json"
    _write_brain_model(model_path)
    profile_path = _build_profile(tmp_path, data_root, model_path)

    payload = run_holdout(profile_path)
    assert "gold_holdout" in payload
    metrics = payload["gold_holdout"]["metrics"]["overall"]
    assert "trade_count" in metrics
