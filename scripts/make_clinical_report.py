"""Generate markdown reports for clinical PhaseResult runs."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from aura.core.reporting import render_clinical_markdown, summarize_phase_result
from aura.core.results import phase_result_from_dict


def load_phase_result(path: Path):
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or "phase" not in data:
        raise ValueError(f"File {path} does not look like a serialized PhaseResult.")
    return phase_result_from_dict(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create markdown report for a serialized PhaseResult JSON file.")
    parser.add_argument("--input", required=True, help="Path to PhaseResult JSON file (from PhaseRunner).")
    parser.add_argument(
        "--output",
        help="Optional output markdown path; defaults to logs/reports/clinical_<timestamp>.md",
    )
    args = parser.parse_args()

    phase_result = load_phase_result(Path(args.input))
    summary = summarize_phase_result(phase_result)
    markdown = render_clinical_markdown(summary)

    out_path = Path(args.output) if args.output else Path("logs") / "reports" / f"clinical_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown)
    print(f"Clinical report saved to {out_path}")


if __name__ == "__main__":
    main()
