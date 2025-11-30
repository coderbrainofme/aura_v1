"""
Single-timeframe discovery runner using BacktestConfig + BacktestEngine.

Example:
PYTHONPATH=. python scripts/run_pass_1_backtest.py --symbol XAUUSD --timeframe 1h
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


def summarize(result) -> str:
    trades = result.trades
    wins = [t for t in trades if t.pnl is not None and t.pnl > 0]
    losses = [t for t in trades if t.pnl is not None and t.pnl < 0]
    win_rate = (len(wins) / len(trades) * 100) if trades else 0.0
    profit_factor = (sum(float(t.pnl) for t in wins) / abs(sum(float(t.pnl) for t in losses))) if losses else float("inf")
    pf_str = f"{profit_factor:.3f}" if profit_factor != float("inf") else "inf"
    return (
        f"Trades {len(trades)} | Wins {len(wins)} | Losses {len(losses)} | "
        f"Win% {win_rate:.2f} | PF {pf_str}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run discovery backtest for a symbol/timeframe.")
    parser.add_argument("--symbol", type=str, required=True)
    parser.add_argument("--timeframe", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--pass2-output", type=str, default=None, help="Optional path to save Pass 2 alpha-mining results.")
    args = parser.parse_args()

    symbol = args.symbol.upper()
    timeframe = Timeframe(args.timeframe)
    input_csv_path = Path("data") / "raw" / symbol / f"{timeframe.value}.csv"
    if not input_csv_path.exists():
        raise FileNotFoundError(f"Missing input file {input_csv_path}")

    candles = load_ohlcv_csv(input_csv_path, symbol=symbol, timeframe=timeframe)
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
    print(summarize(result))

    out_path = Path(args.output) if args.output else Path("data/processed") / f"pass1_{symbol}_{timeframe.value}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([t.model_dump(mode="json") for t in result.trades], indent=2))
    print(f"Saved trade log to {out_path}")

    engine.trade_log = list(result.trades)
    alpha_results = engine.run_pass_2()
    print(f"Alpha-mining results: {len(alpha_results)}")
    if args.pass2_output:
        pass2_path = Path(args.pass2_output)
        pass2_path.parent.mkdir(parents=True, exist_ok=True)
        pass2_path.write_text(json.dumps([r.model_dump(mode="json") for r in alpha_results], indent=2))
        print(f"Saved pass-2 alpha results to {pass2_path}")


if __name__ == "__main__":
    main()
