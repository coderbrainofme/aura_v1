"""Replay a day's backtest and reconcile against live logs."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.enums import Timeframe
from aura.core.logging_types import LiveExecutionLog
from aura.data.ingest import load_ohlcv_csv
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy
from aura.engines.alpha_miner import AlphaMinerEngine
from aura.engines.backtest_engine import BacktestEngine
from aura.engines.news_nlp import NewsNLPEngine
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.engines.reconciliation import reconcile_day
from aura.engines.visual_cnn import VisualCNNEngine
from aura.risk.guardian_config import default_guardian_config
from aura.risk.risk_config import default_gold_risk_config


def load_live_logs(path: Path) -> List[LiveExecutionLog]:
    if not path.exists():
        return []
    logs: List[LiveExecutionLog] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            data = json.loads(line)
            logs.append(
                LiveExecutionLog(
                    bar_time=datetime.fromisoformat(data["bar_time"]),
                    symbol=data["symbol"],
                    timeframe=data["timeframe"],
                    features_hash=data["features_hash"],
                    signal_id=data["signal_id"],
                    order_id=data["order_id"],
                    side=data["side"],
                    size=data["size"],
                    entry_price=data["entry_price"],
                    exit_price=data.get("exit_price"),
                    pnl=data.get("pnl"),
                    latency_ms=data.get("latency_ms"),
                    slippage_bps=data.get("slippage_bps"),
                    meta=data.get("meta"),
                )
            )
    return logs


def run_reconciliation(symbol: str, timeframe: str, date_str: str, config_path: str | None = None) -> Path:
    tf_enum = Timeframe(timeframe)
    trade_date = datetime.fromisoformat(date_str).date()

    candles = load_ohlcv_csv(Path("data") / "raw" / symbol / f"{tf_enum.value}.csv", symbol=symbol, timeframe=tf_enum)
    start = datetime.combine(trade_date, datetime.min.time(), tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    day_candles = [c for c in candles if start <= c.time < end]
    if not day_candles:
        raise ValueError("No candles available for requested date")

    config = BacktestConfig(
        symbol=symbol,
        timeframe=tf_enum.value,
        start=start,
        end=end,
        phase=BacktestPhase.CLINICAL,
        candles=day_candles,
    )

    engine = BacktestEngine(
        alpha_miner=AlphaMinerEngine(),
        programmatic_decoders=ProgrammaticDecoderEngine(),
        visual_cnn=VisualCNNEngine(allow_dummy=True),
        news_engine=NewsNLPEngine(),
    )
    strategy = RsiMeanReversionStrategy(symbol=symbol, timeframe=tf_enum.value)
    risk_cfg = default_gold_risk_config()
    guardian_cfg = default_guardian_config()

    backtest_result = engine.run(config, [strategy], risk_cfg, guardian_cfg)
    live_log_path = Path("logs") / "live" / symbol / f"{trade_date.isoformat()}_executions.jsonl"
    live_logs = load_live_logs(live_log_path)
    report = reconcile_day(
        symbol=symbol,
        timeframe=tf_enum.value,
        trade_date=trade_date,
        live_logs=live_logs,
        backtest_logs=backtest_result.execution_logs,
    )

    out_dir = Path("logs") / "reconciliation" / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{trade_date.isoformat()}.json"
    out_path.write_text(json.dumps(report, indent=2))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile live vs backtest for a trading day.")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--timeframe", required=True)
    parser.add_argument("--date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--config", required=False)
    args = parser.parse_args()

    out_path = run_reconciliation(args.symbol.upper(), args.timeframe, args.date, args.config)
    print(f"Reconciliation report saved to {out_path}")


if __name__ == "__main__":
    main()
