"""Build a Brain Advisor dataset from saved BacktestResult/PhaseResult files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List

import pandas as pd

from dataclasses import dataclass
from typing import Any, Iterable, List, Union
import pandas as pd
from aura.brain.dataset_builder import BrainDatasetBuilder
from aura.core.results import backtest_result_from_dict, phase_result_from_dict
from aura.core.types import TradeRecord
from aura.core.config import BacktestPhase

@dataclass
class MockConfig:
    phase: BacktestPhase
    timeframe: str
    seed: int | None = None

@dataclass
class MockBacktestResult:
    config: MockConfig
    trades: List[TradeRecord]

def load_results(path: Path) -> Iterable:
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "phase" in data:
        phase_result = phase_result_from_dict(data)
        return phase_result.results
    if isinstance(data, dict) and "config" in data:
        return [backtest_result_from_dict(data)]
    if isinstance(data, list):
        # Check if it's a list of trade dicts
        if data and isinstance(data[0], dict) and "entry_price" in data[0]:
             # It's likely a raw trade list
             trades = [TradeRecord(**item) for item in data]
             # infer timeframe from first trade if possible, else default
             timeframe = trades[0].timeframe.value if trades and hasattr(trades[0], 'timeframe') else "1h"
             mock_config = MockConfig(phase=BacktestPhase.DISCOVERY, timeframe=timeframe)
             return [MockBacktestResult(config=mock_config, trades=trades)]
        
        # Fallback: assume list of BacktestResults
        return [backtest_result_from_dict(item) for item in data]
    raise ValueError(f"Unrecognized format in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a Brain dataset from backtest JSON artifacts.")
    parser.add_argument("inputs", nargs="+", help="BacktestResult/PhaseResult JSON files")
    parser.add_argument("--output", required=True, help="Output path (.parquet or .csv)")
    parser.add_argument("--split-label", help="Optional dataset_split label override")
    parser.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    args = parser.parse_args()

    builder = BrainDatasetBuilder()
    rows: List[dict] = []
    for input_path in args.inputs:
        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(path)
        results = load_results(path)
        rows.extend(builder.rows_from_results(results, split_label=args.split_label))

    df = builder.dataframe_from_rows(rows)
    if args.format == "parquet" or args.output.endswith(".parquet"):
        df.to_parquet(args.output, index=False)
    else:
        df.to_csv(args.output, index=False)
    print(f"Brain dataset saved to {args.output} rows={len(df)}")


if __name__ == "__main__":
    main()
