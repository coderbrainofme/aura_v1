"""Run GOLD paper session then reconcile vs backtest."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from aura.engines.reconciliation import reconcile_day
from aura.workflows.gold_profile import build_day_config, build_engine, load_gold_suite
from scripts.reconcile_day import load_live_logs
from scripts.run_live_paper_gold import run_paper_session


def _parse_date(value: str):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).date()


def run_paper_and_reconcile(
    live_config: Path,
    recon_config: Path,
    trade_date,
    out_path: Path,
) -> dict:
    paper_summary = run_paper_session(live_config, trade_date)

    recon_bundle = load_gold_suite(recon_config)
    day_cfg = build_day_config(recon_bundle, trade_date)
    engine = build_engine(recon_bundle.brain_cfg, recon_config.parent)
    strategies = recon_bundle.make_strategies()
    result = engine.run(day_cfg, strategies, recon_bundle.risk_config, recon_bundle.guardian_config)

    live_log_path = Path("logs") / "live" / recon_bundle.symbol / f"{trade_date.isoformat()}_executions.jsonl"
    live_logs = load_live_logs(live_log_path)
    report = reconcile_day(
        symbol=recon_bundle.symbol,
        timeframe=recon_bundle.timeframe,
        trade_date=trade_date,
        live_logs=live_logs,
        backtest_logs=result.execution_logs,
    )

    payload = {
        "date": trade_date.isoformat(),
        "symbol": recon_bundle.symbol,
        "paper": paper_summary,
        "reconciliation": report,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GOLD paper session and reconciliation.")
    parser.add_argument("--live_config", default="config/live_paper_gold.yaml")
    parser.add_argument("--recon_config", default="config/reconcile_gold.yaml")
    parser.add_argument("--date", required=True, help="Trading date YYYY-MM-DD")
    parser.add_argument(
        "--out",
        default="reports/gold_paper_reconcile.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    payload = run_paper_and_reconcile(
        Path(args.live_config),
        Path(args.recon_config),
        _parse_date(args.date),
        Path(args.out),
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
