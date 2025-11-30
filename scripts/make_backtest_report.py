"""Generate Markdown reports from serialized BacktestResult artifacts."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from aura.core.reporting import render_backtest_markdown, summarize_backtest
from aura.core.results import backtest_result_from_dict


def _load_result_file(path: Path):
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "config" in data:
        return [backtest_result_from_dict(data)]
    if isinstance(data, list):
        return [backtest_result_from_dict(item) for item in data if isinstance(item, dict) and "config" in item]
    raise ValueError(f"Unsupported backtest result format in {path}")


def load_results(input_path: Path):
    if input_path.is_dir():
        results = []
        for file in sorted(input_path.glob("*.json")):
            results.extend(_load_result_file(file))
        return results
    if input_path.is_file():
        return _load_result_file(input_path)
    raise FileNotFoundError(f"No such file or directory: {input_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create Markdown summary for one or more BacktestResult JSON files.")
    parser.add_argument("--input", required=True, help="Path to a serialized BacktestResult JSON file or directory.")
    parser.add_argument(
        "--output",
        help="Optional output Markdown path. Defaults to logs/reports/backtest_<timestamp>.md",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    results = load_results(input_path)
    if not results:
        raise SystemExit("No BacktestResult objects were loaded; aborting.")

    sections: List[str] = []
    for idx, result in enumerate(results, start=1):
        summary = summarize_backtest(result)
        markdown = render_backtest_markdown(summary)
        if len(results) > 1:
            sections.append(f"<!-- Report {idx}/{len(results)} -->\n{markdown}")
        else:
            sections.append(markdown)

    combined = "\n\n---\n\n".join(sections)
    out_path = Path(args.output) if args.output else Path("logs") / "reports" / f"backtest_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(combined)
    print(f"Backtest report written to {out_path}")


if __name__ == "__main__":
    main()
