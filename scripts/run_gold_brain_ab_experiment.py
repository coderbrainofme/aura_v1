"""Run GOLD backtests with Brain OFF vs ON configurations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from aura.workflows.gold_profile import GoldSuite, load_gold_suite, run_suite
from aura.workflows.gold_metrics import summarize_results


def _load_bundle(path: Path) -> GoldSuite:
    return load_gold_suite(path)


def _run_single(path: Path) -> Dict[str, object]:
    bundle = _load_bundle(path)
    strategies = bundle.make_strategies()
    phase_results = run_suite(bundle, strategies)
    combined = phase_results["discovery"] + phase_results["clinical"]
    return summarize_results(combined, bundle.risk_config.starting_equity)


def run_ab_experiment(config_off: Path, config_on: Path) -> Dict[str, object]:
    off_summary = _run_single(config_off)
    on_summary = _run_single(config_on)
    return {
        "gold_brain_ab_experiment": {
            "off": off_summary,
            "on": on_summary,
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GOLD Brain OFF vs ON experiment.")
    parser.add_argument("--config_off", required=True, help="Path to the Brain OFF backtest YAML.")
    parser.add_argument("--config_on", required=True, help="Path to the Brain ON backtest YAML.")
    parser.add_argument(
        "--out",
        default="reports/gold_brain_ab_experiment.json",
        help="Where to write the aggregated JSON report.",
    )
    args = parser.parse_args()

    config_off = Path(args.config_off).resolve()
    config_on = Path(args.config_on).resolve()
    payload = run_ab_experiment(config_off, config_on)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"GOLD Brain A/B experiment written to {out_path}")


if __name__ == "__main__":
    main()
