from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))

import yaml

from scripts.run_gold_brain_ab_experiment import run_ab_experiment


def _write_sample(csv_path: Path, start: datetime, bars: int = 180) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    price = 1900.0
    lines = []
    for idx in range(bars):
        ts = start + timedelta(minutes=idx)
        drift = (-1) ** idx * (5 + (idx % 5))
        open_price = price
        close_price = price + drift * 0.3
        high = max(open_price, close_price) + 0.2
        low = min(open_price, close_price) - 0.2
        volume = 800 + idx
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


def _build_config(data_root: Path, brain_cfg: dict, tmp_path: Path) -> Path:
    cfg = {
        "symbol": "XAUUSD",
        "timeframe": "1m",
        "data_root": str(data_root),
        "strategies": [{"name": "rsi_mean_reversion", "params": {"rsi_oversold": 35, "rsi_overbought": 65}}],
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
                "end": "2024-01-01T02:00:00Z",
            }
        ],
        "clinical": [
            {
                "start": "2024-01-01T02:00:00Z",
                "end": "2024-01-01T04:00:00Z",
                "chaos_variants": 1,
                "seed": 77,
            }
        ],
        "brain": brain_cfg,
    }
    cfg_path = tmp_path / f"{brain_cfg.get('mode', 'off')}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_run_gold_brain_ab_experiment(tmp_path: Path) -> None:
    data_root = tmp_path / "raw"
    csv_path = data_root / "XAUUSD" / "1m.csv"
    _write_sample(csv_path, datetime(2024, 1, 1, 0, 0))
    model_path = tmp_path / "brain.json"
    _write_brain_model(model_path)

    cfg_off = _build_config(data_root, {"enabled": False, "mode": "off"}, tmp_path)
    cfg_on = _build_config(
        data_root,
        {
            "enabled": True,
            "mode": "size_bias",
            "model_path": str(model_path),
        },
        tmp_path,
    )

    payload = run_ab_experiment(cfg_off, cfg_on)
    assert "gold_brain_ab_experiment" in payload
    off_metrics = payload["gold_brain_ab_experiment"]["off"]
    on_metrics = payload["gold_brain_ab_experiment"]["on"]
    assert "overall" in off_metrics and "overall" in on_metrics
    assert off_metrics["overall"]["trade_count"] >= 0
