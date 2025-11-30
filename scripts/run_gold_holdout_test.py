"""Execute the GOLD v1 profile on the configured holdout window."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aura.workflows.gold_profile import build_engine, build_holdout_config, load_gold_suite
from aura.workflows.gold_metrics import summarize_results


def run_holdout(profile_path: Path) -> dict:
    bundle = load_gold_suite(profile_path)
    holdout_cfg = build_holdout_config(bundle)
    if not holdout_cfg:
        raise ValueError("Profile config missing holdout.start/end")
    strategies = bundle.make_strategies()
    engine = build_engine(bundle.brain_cfg, profile_path.parent)
    result = engine.run(holdout_cfg, strategies, bundle.risk_config, bundle.guardian_config)
    metrics = summarize_results([result], bundle.risk_config.starting_equity)
    equity_curve = [(ts.isoformat(), value) for ts, value in result.equity_curve]
    payload = {
        "gold_holdout": {
            "config": {
                "symbol": bundle.symbol,
                "timeframe": bundle.timeframe,
                "start": holdout_cfg.start.isoformat(),
                "end": holdout_cfg.end.isoformat(),
                "brain_mode": (bundle.brain_cfg or {}).get("mode", "off") if bundle.brain_cfg else "off",
            },
            "metrics": metrics,
            "equity_curve": equity_curve,
        }
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GOLD holdout test.")
    parser.add_argument("--config", default="config/gold_v1_profile.yaml")
    parser.add_argument(
        "--out",
        default="reports/gold_holdout_result.json",
        help="Where to write the holdout JSON report.",
    )
    args = parser.parse_args()

    payload = run_holdout(Path(args.config))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Holdout report saved to {out_path}")


if __name__ == "__main__":
    main()
