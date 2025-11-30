# Runbook: Paper Live Loop

Goal: replay a trading day bar-by-bar with the exact engines used in backtests, log every decision, and reconcile the paper feed vs backtest at EOD.

## Configuration
- Base file: `config/live_paper_gold.yaml`
  - `mode: "paper"` is mandatory (script refuses `"live"` until future approvals).
  - `start`/`end`: UTC ISO timestamps delimiting the session range.
  - `hold_bars`: number of bars to keep positions open before auto-exit.
  - `strategies`: same registry names used by the CLI (e.g., `ict_liquidity_fvg`, `trend_pullback`).
  - `risk` / `guardian`: reuse the same structures as backtests to maintain consistent guardrails.

## Running the Loop
```bash
PYTHONPATH=. python scripts/run_live_paper.py --config config/live_paper_gold.yaml
```

What happens:
1. Candles between `start` and `end` are streamed through Cerberus, decoders, AlphaFactory, Portfolio, Guardian (same as backtest).
2. For each bar:
   - Signals logged to `logs/live/<symbol>/<date>_signals.jsonl`.
   - Guardian state changes/vetoes logged to `..._guardian.jsonl`.
   - Portfolio snapshots logged to `..._portfolio.jsonl`.
   - Executions logged to `..._executions.jsonl` (once positions close).
3. End-of-day: script automatically calls `scripts/reconcile_day.run_reconciliation`, producing a drift report under `logs/reconciliation/<symbol>/<date>.json`.

## Validation Checklist
1. **Logs present** – verify all four JSONL files exist for the trading day; inspect guardian veto counts before trusting the run.
2. **Reconciliation** – open the generated `logs/reconciliation/<symbol>/<date>.json` and confirm match rate / pnl deltas are acceptable.
3. **Guardian state** – ensure `guardian_events` in logs do not remain in HALT for the entire day; if so, adjust configs before next session.
4. **Reporting** – feed the `logs/backtests/*.json` artefact for the same config into `scripts/make_backtest_report.py` to compare expectations vs paper behaviour.

## Safety Rails
- The script refuses configs with `mode != "paper"`.
- Charged GuardianConfig defaults halt trading on large per-strategy drawdowns; per-strategy cooling must be explicit if you relax these thresholds.
- Treat JSONL logs as immutable evidence—do not hand-edit, as `reconcile_day` assumes a strict schema.
