"""
Run discovery backtests across multiple timeframes using PhaseRunner.

- Loads historical data per timeframe.
- Builds BacktestConfig objects with candles + date range.
- Runs PhaseRunner (discovery) with RSI mean-reversion strategy.
- Logs metrics + raw trades and triggers optional Telegram notify.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.enums import Timeframe
from aura.core.results import BacktestResult
from aura.data.ingest import load_ohlcv_csv
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy
from aura.engines.alpha_miner import AlphaMinerEngine
from aura.engines.backtest_engine import BacktestEngine
from aura.engines.news_nlp import NewsNLPEngine
from aura.engines.programmatic_decoders import ProgrammaticDecodersEngine
from aura.engines.visual_cnn import VisualCNNEngine
from aura.risk.guardian_config import default_guardian_config
from aura.risk.risk_config import default_gold_risk_config
from aura.sim.phase_runner import PhaseRunner


def summarize(result: BacktestResult) -> Dict[str, float]:
    trades = result.trades
    wins = [t for t in trades if t.pnl is not None and t.pnl > 0]
    losses = [t for t in trades if t.pnl is not None and t.pnl < 0]
    win_rate = (len(wins) / len(trades) * 100) if trades else 0.0
    profit_factor = (sum(float(t.pnl) for t in wins) / abs(sum(float(t.pnl) for t in losses))) if losses else float("inf")
    total_pnl = sum(float(t.pnl or 0) for t in trades)
    return {
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 3) if profit_factor != float("inf") else float("inf"),
        "total_pnl": round(total_pnl, 3),
        "max_dd_pct": round(result.max_drawdown_pct, 2),
    }


def maybe_notify(metrics: Dict[str, float], timeframe: str) -> None:
    if os.getenv("AURA_NOTIFY_TELEGRAM") != "1":
        return
    try:
        from aura.engines.telegram_notifier import TelegramNotifier
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"Telegram notifier unavailable: {exc}")
        return
    try:
        notifier = TelegramNotifier()
        msg = (
            f"Aura Discovery {timeframe} summary\n"
            f"Trades: {metrics['trades']} | Wins: {metrics['wins']} | Losses: {metrics['losses']}\n"
            f"Win%: {metrics['win_rate_pct']} | PF: {metrics['profit_factor']} | MaxDD: {metrics['max_dd_pct']} | PnL: {metrics['total_pnl']}"
        )
        notifier.send_message(msg)
        print("Telegram summary sent.")
    except Exception as exc:  # pragma: no cover - best effort
        print(f"Telegram notify failed: {exc}")


def build_configs(symbol: str, timeframe_values: List[str]) -> List[BacktestConfig]:
    configs: List[BacktestConfig] = []
    for tf_str in timeframe_values:
        tf_enum = Timeframe(tf_str)
        file_path = Path("data") / "raw" / symbol / f"{tf_enum.value}.csv"
        if not file_path.exists():
            print(f"Data file not found for timeframe {tf_str} at {file_path}. Skipping.")
            continue
        candles = load_ohlcv_csv(file_path, symbol=symbol, timeframe=tf_enum)
        if not candles:
            continue
        config = BacktestConfig(
            symbol=symbol,
            timeframe=tf_enum.value,
            start=candles[0].time,
            end=candles[-1].time,
            phase=BacktestPhase.DISCOVERY,
            candles=candles,
        )
        configs.append(config)
    return configs


def run() -> None:
    symbol = "XAUUSD"
    timeframes_to_process = ["1d", "4h", "1h", "30m", "15m", "5m", "1m"]

    configs = build_configs(symbol, timeframes_to_process)
    if not configs:
        print("No configs available to run.")
        return

    alpha_miner = AlphaMinerEngine()
    programmatic_decoders = ProgrammaticDecodersEngine()
    visual_cnn = VisualCNNEngine(allow_dummy=not bool(os.getenv("AURA_CNN_MODEL_PATH")))
    news_engine = NewsNLPEngine()
    engine = BacktestEngine(
        alpha_miner=alpha_miner,
        programmatic_decoders=programmatic_decoders,
        visual_cnn=visual_cnn,
        news_engine=news_engine,
    )
    runner = PhaseRunner(engine)
    strategy = RsiMeanReversionStrategy(symbol=symbol, timeframe=configs[0].timeframe)
    risk_config = default_gold_risk_config()
    guardian_config = default_guardian_config()

    print("--- Starting Sequential Discovery Backtest ---")
    phase_result = runner.run_discovery(configs, [strategy], risk_config, guardian_config)

    for result in phase_result.results:
        metrics = summarize(result)
        print(f"\n--- {result.config.timeframe} Metrics: {metrics}")

        out_path = Path("data/processed") / f"pass_1_trades_{result.config.timeframe}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        trade_log_dicts = [trade.model_dump(mode="json") for trade in result.trades]
        out_path.write_text(json.dumps(trade_log_dicts, indent=2))
        print(f"Saved {len(result.trades)} trades to {out_path}")

        maybe_notify(metrics, result.config.timeframe)

        engine.trade_log = list(result.trades)
        alpha_results = engine.run_pass_2()
        print(f"Alpha-mining fixes generated: {len(alpha_results)}")

    print("\n--- Discovery Backtest Complete ---")


if __name__ == "__main__":
    run()
