"""Build a Brain Advisor dataset by running configured backtests."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import yaml

from aura.brain.dataset_builder import BrainDatasetBuilder
from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.enums import Timeframe
from aura.core.features import BASE_V1_SCHEMA
from aura.core.results import BacktestResult
from aura.core.strategy import Strategy
from aura.data.ingest import load_ohlcv_csv
from aura.engines.alpha_factory import create_strategy
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy
from aura.engines.alpha_miner import AlphaMinerEngine
from aura.engines.backtest_engine import BacktestEngine
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.risk.guardian_config import GuardianConfig, default_guardian_config
from aura.risk.risk_config import RiskConfig, default_gold_risk_config
from aura.sim.phase_runner import PhaseRunner


def _parse_datetime(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError("Dataset config must be a mapping.")
    return data


def _build_strategies(config_node: Any, symbol: str, timeframe: str) -> List[Strategy]:
    if not config_node:
        return [RsiMeanReversionStrategy(symbol=symbol, timeframe=timeframe)]
    strategies: List[Strategy] = []
    for entry in config_node:
        name = entry["name"]
        params = entry.get("params", {}) or {}
        params.setdefault("symbol", symbol)
        params.setdefault("timeframe", timeframe)
        strategies.append(create_strategy(name, **params))
    return strategies or [RsiMeanReversionStrategy(symbol=symbol, timeframe=timeframe)]


def _load_candles(symbol: str, timeframe: str, data_root: Path, cache: Dict[Tuple[str, str], List]) -> List:
    key = (symbol, timeframe)
    if key in cache:
        return cache[key]
    tf_enum = Timeframe(timeframe)
    csv_path = data_root / symbol / f"{tf_enum.value}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing data file: {csv_path}")
    candles = load_ohlcv_csv(csv_path, symbol=symbol, timeframe=tf_enum)
    cache[key] = candles
    return candles


def _slice_candles(candles: Iterable, start: datetime, end: datetime) -> List:
    return [c for c in candles if start <= c.time <= end]


def _rename_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for col in df.columns:
        if col.startswith("feat__"):
            feature_name = col.replace("feat__", "")
            clean = feature_name.replace(".", "_").replace("/", "_")
            rename_map[col] = f"feature_{clean}"
    return df.rename(columns=rename_map)


def _summaries(df: pd.DataFrame) -> Dict[str, Any]:
    win_rate = float(df["is_win"].mean()) if not df.empty else 0.0
    avg_r = float(df["r_multiple"].mean()) if "r_multiple" in df.columns else 0.0
    per_strategy = df["strategy_name"].value_counts().to_dict() if "strategy_name" in df.columns else {}
    return {
        "rows": len(df),
        "win_rate": win_rate,
        "avg_r_multiple": avg_r,
        "per_strategy": per_strategy,
    }


def _validate_dataset(df: pd.DataFrame, min_rows: int, dominance_threshold: float) -> None:
    total_rows = len(df)
    if total_rows < min_rows:
        raise ValueError(f"Dataset too small: {total_rows} rows < min_rows {min_rows}")
    if "strategy_name" in df.columns and not df.empty:
        counts = df["strategy_name"].value_counts(normalize=True)
        top_ratio = float(counts.iloc[0])
        if top_ratio > dominance_threshold:
            raise ValueError(
                f"Dataset dominated by '{counts.index[0]}' ({top_ratio:.2%}) > allowed {dominance_threshold:.0%}"
            )


def build_backtest_configs(dataset_cfg: Dict[str, Any], config_path: Path) -> Dict[Tuple[BacktestPhase, str, str], List[BacktestConfig]]:
    symbol_default = dataset_cfg.get("symbol", "XAUUSD")
    data_root = Path(dataset_cfg.get("data_root", "data/raw"))
    if not data_root.is_absolute():
        data_root = (config_path.parent / data_root).resolve()
    runs = dataset_cfg.get("runs") or []
    if not runs:
        raise ValueError("Dataset config must include at least one run entry.")

    candle_cache: Dict[Tuple[str, str], List] = {}
    configs: Dict[Tuple[BacktestPhase, str, str], List[BacktestConfig]] = defaultdict(list)
    for run in runs:
        symbol = run.get("symbol", symbol_default)
        timeframe = run.get("timeframe") or dataset_cfg.get("timeframes", [None])[0]
        if not timeframe:
            raise ValueError("Each run must specify a timeframe or provide a default in timeframes.")
        start = _parse_datetime(run["start"])
        end = _parse_datetime(run["end"])
        phases = run.get("phases") or [dataset_cfg.get("phase", "discovery")]
        chaos_variants = int(run.get("chaos_variants", 0))
        seed = run.get("seed")
        candles_full = _load_candles(symbol, timeframe, data_root, candle_cache)
        sliced = _slice_candles(candles_full, start, end)
        if not sliced:
            print(f"[WARN] No candles for {symbol} {timeframe} between {start} and {end}; skipping run.")
            continue
        for phase_name in phases:
            phase = BacktestPhase(phase_name.lower())
            cfg = BacktestConfig(
                symbol=symbol,
                timeframe=timeframe,
                start=start,
                end=end,
                phase=phase,
                chaos_variants=chaos_variants,
                seed=seed,
                candles=list(sliced),
            )
            configs[(phase, symbol, timeframe)].append(cfg)
    return configs


def run_backtests(
    grouped_configs: Dict[Tuple[BacktestPhase, str, str], List[BacktestConfig]],
    strategies_cfg: Any,
) -> Dict[Tuple[BacktestPhase, str, str], List[BacktestResult]]:
    results: Dict[Tuple[BacktestPhase, str, str], List[BacktestResult]] = {}
    for (phase, symbol, timeframe), configs in grouped_configs.items():
        if not configs:
            continue
        engine = BacktestEngine(
            alpha_miner=AlphaMinerEngine(),
            programmatic_decoders=ProgrammaticDecoderEngine(),
        )
        runner = PhaseRunner(engine)
        strategies = _build_strategies(strategies_cfg, symbol, timeframe)
        risk_cfg: RiskConfig = default_gold_risk_config()
        guardian_cfg: GuardianConfig = default_guardian_config()
        if phase == BacktestPhase.DISCOVERY:
            phase_result = runner.run_discovery(configs, strategies, risk_cfg, guardian_cfg)
        else:
            phase_result = runner.run_clinical(configs, strategies, risk_cfg, guardian_cfg)
        results[(phase, symbol, timeframe)] = phase_result.results
    return results


def build_dataset(df_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    builder = BrainDatasetBuilder(feature_keys=BASE_V1_SCHEMA.names())
    df = builder.dataframe_from_rows(df_rows)
    if df.empty:
        return df
    df = _rename_feature_columns(df)
    df["is_win"] = df["win_flag"].fillna(0).astype(int)
    df = df.drop(columns=["win_flag"], errors="ignore")
    df = df.dropna(subset=["pnl", "r_multiple", "strategy_name", "timestamp_entry"])
    df = df[np.isfinite(df["pnl"]) & np.isfinite(df["r_multiple"])]
    df = df.reset_index(drop=True)
    return df


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    try:
        df.to_parquet(path, index=False)
    except ImportError:
        print(
            "[WARN] pyarrow/fastparquet unavailable; storing pickle at requested parquet path.",
            file=sys.stderr,
        )
        df.to_pickle(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make Brain Advisor dataset from configured backtests.")
    parser.add_argument("--config", required=True, help="Path to brain dataset YAML config")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = _load_yaml(config_path)
    grouped_configs = build_backtest_configs(cfg, config_path)
    backtest_results = run_backtests(grouped_configs, cfg.get("strategies"))

    rows: List[Dict[str, Any]] = []
    builder = BrainDatasetBuilder(feature_keys=BASE_V1_SCHEMA.names())
    for (phase, _, _), results in backtest_results.items():
        split_label = phase.value
        rows.extend(builder.rows_from_results(results, split_label=split_label))

    df = build_dataset(rows)
    filters = cfg.get("filters", {}) or {}
    min_rows = int(filters.get("min_rows", 10_000))
    dominance_threshold = float(filters.get("max_strategy_dominance", 0.8))
    if df.empty:
        raise ValueError("No rows produced for Brain dataset.")
    _validate_dataset(df, min_rows=min_rows, dominance_threshold=dominance_threshold)

    output_cfg = cfg.get("output") or {}
    parquet_path = Path(output_cfg.get("parquet", "data/brain/gold_brain_dataset.parquet"))
    if not parquet_path.is_absolute():
        parquet_path = (config_path.parent / parquet_path).resolve()
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    _write_parquet(df, parquet_path)

    sample_csv = output_cfg.get("sample_csv")
    if sample_csv:
        sample_path = Path(sample_csv)
        if not sample_path.is_absolute():
            sample_path = (config_path.parent / sample_path).resolve()
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        df.head(500).to_csv(sample_path, index=False)

    stats = _summaries(df)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
