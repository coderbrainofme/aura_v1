"""
Run Pass 1 + Pass 2 (alpha-mining) via BacktestConfig for a symbol/timeframe.

Example:
PYTHONPATH=. python scripts/run_pass_2_alpha_mining.py --symbol XAUUSD --timeframe 1h
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.enums import Timeframe
from aura.data.ingest import load_ohlcv_csv
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy
from aura.engines.alpha_miner import AlphaMinerEngine
from aura.engines.backtest_engine import BacktestEngine
from aura.engines.news_nlp import NewsNLPEngine
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.engines.visual_cnn import VisualCNNEngine
from aura.risk.guardian_config import default_guardian_config
from aura.risk.risk_config import default_gold_risk_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pass 1 + Pass 2 alpha-mining for a symbol/timeframe.")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--timeframe", required=True)
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()

    symbol = args.symbol.upper()
    timeframe = Timeframe(args.timeframe)
    input_csv = Path("data") / "raw" / symbol / f"{timeframe.value}.csv"
    if not input_csv.exists():
        raise FileNotFoundError(f"Missing input file {input_csv}")

    candles = load_ohlcv_csv(input_csv, symbol=symbol, timeframe=timeframe)
    config = BacktestConfig(
        symbol=symbol,
        timeframe=timeframe.value,
        start=candles[0].time,
        end=candles[-1].time,
        phase=BacktestPhase.DISCOVERY,
        candles=candles,
    )

    engine = BacktestEngine(
        alpha_miner=AlphaMinerEngine(),
        programmatic_decoders=ProgrammaticDecoderEngine(),
        visual_cnn=VisualCNNEngine(allow_dummy=not bool(os.getenv("AURA_CNN_MODEL_PATH"))),
        news_engine=NewsNLPEngine(),
    )
    strategy = RsiMeanReversionStrategy(symbol=symbol, timeframe=timeframe.value)
    risk_config = default_gold_risk_config()
    guardian_config = default_guardian_config()

    result = engine.run(config, [strategy], risk_config, guardian_config)
    engine.trade_log = list(result.trades)
    fixes = engine.run_pass_2()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trade_path = out_dir / f"pass1_{symbol}_{timeframe.value}.json"
    fixes_path = out_dir / f"pass2_fixes_{symbol}_{timeframe.value}.json"

    trade_path.write_text(json.dumps([t.model_dump(mode="json") for t in result.trades], indent=2))
    fixes_path.write_text(json.dumps([f.model_dump(mode="json") for f in fixes], indent=2))

    print(f"Trades: {len(result.trades)} saved to {trade_path}")
    print(f"Alpha-mining fixes: {len(fixes)} saved to {fixes_path}")


if __name__ == "__main__":
    main()
