"""Pretty-print the GOLD v1 profile configuration."""
from __future__ import annotations

import argparse
from pathlib import Path

from aura.workflows.gold_profile import load_gold_suite


def format_profile(path: Path) -> str:
    bundle = load_gold_suite(path)
    data = bundle.data
    lines = [f"GOLD v1 profile: {bundle.symbol} / {bundle.timeframe}"]
    lines.append(f"Data root: {bundle.data_root}")
    lines.append("")
    lines.append("Strategies:")
    strategies = data.get("strategies", []) or []
    if not strategies:
        lines.append("- (default RSI)")
    else:
        for entry in strategies:
            enabled = entry.get("enabled", True)
            params = entry.get("params", {})
            lines.append(f"- {entry['name']} | enabled={enabled} | params={params}")
    lines.append("")
    risk = data.get("risk", {})
    lines.append(f"Risk config: {risk}")
    guardian = data.get("guardian", {})
    lines.append(f"Guardian config: {guardian}")
    brain = data.get("brain", {})
    if brain:
        lines.append(f"Brain mode: {brain.get('mode', 'off')} | model={brain.get('model_path')}")
    else:
        lines.append("Brain mode: off")
    holdout = data.get("holdout")
    if holdout:
        lines.append(f"Holdout window: {holdout.get('start')} -> {holdout.get('end')}")
    else:
        lines.append("Holdout window: not set")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the GOLD v1 profile summary.")
    parser.add_argument("--config", default="config/gold_v1_profile.yaml", help="Gold profile YAML path")
    args = parser.parse_args()
    summary = format_profile(Path(args.config))
    print(summary)


if __name__ == "__main__":
    main()
