"""Helpers for loading GOLD-specific workflow configs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import yaml

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.enums import Timeframe
from aura.core.results import BacktestResult
from aura.core.strategy import Strategy
from aura.data.ingest import load_ohlcv_csv
from aura.engines.alpha_factory import create_strategy
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy
from aura.engines.alpha_miner import AlphaMinerEngine
from aura.engines.backtest_engine import BacktestEngine
from aura.engines.brain_advisor import BrainAdvisor
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.risk.guardian_config import GuardianConfig, default_guardian_config
from aura.risk.risk_config import RiskConfig, default_gold_risk_config
from aura.sim.phase_runner import PhaseRunner


@dataclass
class GoldSuite:
    """Parsed GOLD config plus ready-to-run BacktestConfig lists."""

    path: Path
    data: Dict[str, object]
    symbol: str
    timeframe: str
    data_root: Path
    discovery_configs: List[BacktestConfig]
    clinical_configs: List[BacktestConfig]
    strategies_cfg: Sequence[Dict[str, object]]
    risk_config: RiskConfig
    guardian_config: GuardianConfig
    brain_cfg: Optional[Dict[str, object]]
    holdout_range: Optional[Dict[str, datetime]]

    def make_strategies(self) -> List[Strategy]:
        return build_strategies(self.strategies_cfg, self.symbol, self.timeframe)


_candle_cache: Dict[tuple[str, str, Path], List] = {}


def _parse_datetime(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _resolve_data_root(raw: Optional[str], base: Path) -> Path:
    if not raw:
        return (base / "data" / "raw").resolve()
    path = Path(raw)
    if not path.is_absolute():
        path = (base / path).resolve()
    return path


def _load_yaml(path: Path) -> Dict[str, object]:
    if not path.exists():  # pragma: no cover - config guardrail
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):  # pragma: no cover - config guardrail
        raise ValueError("YAML root must be a mapping")
    return data


def _load_candles(symbol: str, timeframe: str, data_root: Path) -> List:
    key = (symbol, timeframe, data_root)
    if key in _candle_cache:
        return _candle_cache[key]
    tf_enum = Timeframe(timeframe)
    csv_path = data_root / symbol / f"{tf_enum.value}.csv"
    candles = load_ohlcv_csv(csv_path, symbol=symbol, timeframe=tf_enum)
    _candle_cache[key] = candles
    return candles


def _build_configs(
    runs: Optional[Sequence[Dict[str, object]]],
    *,
    phase: BacktestPhase,
    symbol: str,
    timeframe: str,
    candles: Sequence,
) -> List[BacktestConfig]:
    configs: List[BacktestConfig] = []
    if not runs:
        return configs
    for run in runs:
        start = _parse_datetime(str(run["start"]))
        end = _parse_datetime(str(run["end"]))
        chaos = int(run.get("chaos_variants", 0))
        seed = run.get("seed")
        configs.append(
            BacktestConfig(
                symbol=symbol,
                timeframe=timeframe,
                start=start,
                end=end,
                phase=phase,
                chaos_variants=chaos,
                seed=seed,
                candles=list(candles),
            )
        )
    return configs


def load_gold_suite(path: Path) -> GoldSuite:
    data = _load_yaml(path)
    symbol = str(data.get("symbol", "XAUUSD")).upper()
    timeframe = str(data.get("timeframe", "1m"))
    base_dir = path.resolve().parent
    data_root = _resolve_data_root(data.get("data_root"), base_dir)
    candles = _load_candles(symbol, timeframe, data_root)

    discovery_cfgs = _build_configs(
        data.get("discovery"),
        phase=BacktestPhase.DISCOVERY,
        symbol=symbol,
        timeframe=timeframe,
        candles=candles,
    )
    clinical_cfgs = _build_configs(
        data.get("clinical"),
        phase=BacktestPhase.CLINICAL,
        symbol=symbol,
        timeframe=timeframe,
        candles=candles,
    )

    risk = data.get("risk")
    guardian = data.get("guardian")
    risk_cfg = RiskConfig(**risk) if risk else default_gold_risk_config()
    guardian_cfg = GuardianConfig(**guardian) if guardian else default_guardian_config()

    holdout_node = data.get("holdout")
    holdout = None
    if isinstance(holdout_node, dict) and holdout_node.get("start") and holdout_node.get("end"):
        holdout = {
            "start": _parse_datetime(str(holdout_node["start"])),
            "end": _parse_datetime(str(holdout_node["end"])),
        }

    return GoldSuite(
        path=path,
        data=data,
        symbol=symbol,
        timeframe=timeframe,
        data_root=data_root,
        discovery_configs=discovery_cfgs,
        clinical_configs=clinical_cfgs,
        strategies_cfg=data.get("strategies", []) or [],
        risk_config=risk_cfg,
        guardian_config=guardian_cfg,
        brain_cfg=data.get("brain"),
        holdout_range=holdout,
    )


def build_strategies(entries: Sequence[Dict[str, object]] | None, symbol: str, timeframe: str) -> List[Strategy]:
    if not entries:
        return [RsiMeanReversionStrategy(symbol=symbol, timeframe=timeframe)]
    strategies: List[Strategy] = []
    for item in entries:
        if not item:
            continue
        enabled = item.get("enabled", True)
        if not enabled:
            continue
        params = dict(item.get("params", {}))
        params.setdefault("symbol", symbol)
        params.setdefault("timeframe", timeframe)
        strategies.append(create_strategy(item["name"], **params))
    return strategies or [RsiMeanReversionStrategy(symbol=symbol, timeframe=timeframe)]


def build_brain_advisor(cfg: Optional[Dict[str, object]], base_dir: Path) -> BrainAdvisor | None:
    if not cfg or not cfg.get("enabled"):
        return None
    def _resolve(raw: Optional[str]) -> Optional[Path]:
        if not raw:
            return None
        candidate = Path(str(raw))
        if not candidate.is_absolute():
            candidate = (base_dir / candidate).resolve()
        return candidate

    try:
        return BrainAdvisor(
            model_path=str(_resolve(cfg.get("model_path"))) if cfg.get("model_path") else None,
            metadata_path=str(_resolve(cfg.get("metadata_path"))) if cfg.get("metadata_path") else None,
            feature_names=cfg.get("feature_names"),
            mode=str(cfg.get("mode", "off")),
        )
    except Exception as exc:  # pragma: no cover - defensive guardrail
        print(f"[WARN] BrainAdvisor disabled: {exc}")
        return None


def build_engine(brain_cfg: Optional[Dict[str, object]], base_dir: Path) -> BacktestEngine:
    return BacktestEngine(
        alpha_miner=AlphaMinerEngine(),
        programmatic_decoders=ProgrammaticDecoderEngine(),
        brain_advisor=build_brain_advisor(brain_cfg, base_dir),
    )


def run_suite(bundle: GoldSuite, strategies: List[Strategy]) -> Dict[str, List[BacktestResult]]:
    engine = build_engine(bundle.brain_cfg, bundle.path.parent)
    runner = PhaseRunner(engine)
    outputs: Dict[str, List[BacktestResult]] = {}
    if bundle.discovery_configs:
        discovery = runner.run_discovery(bundle.discovery_configs, strategies, bundle.risk_config, bundle.guardian_config)
        outputs["discovery"] = discovery.results
    else:
        outputs["discovery"] = []
    if bundle.clinical_configs:
        clinical = runner.run_clinical(bundle.clinical_configs, strategies, bundle.risk_config, bundle.guardian_config)
        outputs["clinical"] = clinical.results
    else:
        outputs["clinical"] = []
    return outputs


def build_holdout_config(bundle: GoldSuite) -> Optional[BacktestConfig]:
    if not bundle.holdout_range:
        return None
    start = bundle.holdout_range["start"]
    end = bundle.holdout_range["end"]
    candles = _load_candles(bundle.symbol, bundle.timeframe, bundle.data_root)
    return BacktestConfig(
        symbol=bundle.symbol,
        timeframe=bundle.timeframe,
        start=start,
        end=end,
        phase=BacktestPhase.CLINICAL,
        candles=list(candles),
    )


def build_day_config(bundle: GoldSuite, trade_date: date) -> BacktestConfig:
    start = datetime.combine(trade_date, datetime.min.time(), tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    candles = _load_candles(bundle.symbol, bundle.timeframe, bundle.data_root)
    return BacktestConfig(
        symbol=bundle.symbol,
        timeframe=bundle.timeframe,
        start=start,
        end=end,
        phase=BacktestPhase.CLINICAL,
        candles=list(candles),
    )


def load_yaml_only(path: Path) -> Dict[str, object]:
    return _load_yaml(path)


__all__ = [
    "GoldSuite",
    "load_gold_suite",
    "build_strategies",
    "build_brain_advisor",
    "build_engine",
    "run_suite",
    "build_holdout_config",
    "build_day_config",
    "load_yaml_only",
]
