# Runbook: Backtesting (Discovery & Clinical)

This runbook describes how to execute reproducible backtests with Aura v1, generate reports, and classify strategies for Phase 1 (Discovery) and Phase 2 (Clinical) workflows.

## Prerequisites
- Data under `data/raw/<SYMBOL>/<timeframe>.csv`.
- Config YAMLs (examples in `config/backtest_gold_rsi.yaml` and `config/clinical_gold_rsi.yaml`).
- Virtualenv dependencies installed; CLI entrypoint `aura` available (via `python -m aura.cli.main ...` if needed).

## Phase 1 – Discovery
1. **Configure** `config/backtest_gold_rsi.yaml` (or copy + edit).  
   - Set `symbol`, `timeframe`, `start/end` window.  
   - Add `strategies:` list (registered names + params).  
   - Tune `risk` / `guardian` thresholds for exploratory mode (looser chaos settings).
2. **Run**:
   ```bash
   PYTHONPATH=. aura backtest --config config/backtest_gold_rsi.yaml
   ```
   - Backtest logs summary to stdout, saves full JSON under `logs/backtests/`.
3. **Report**:
   ```bash
   python scripts/make_backtest_report.py --input logs/backtests/<run>.json
   ```
   - Generates Markdown under `logs/reports/backtest_<timestamp>.md` with per-strategy stats and guardian events.

## Phase 2 – Clinical
1. **Define Config Set** – use `config/clinical_gold_rsi.yaml` with `runs:` or `configs:` list covering multiple date slices / chaos seeds. Ensure `phase: "clinical"` and `chaos_variants` > 0 for robustness.
2. **Execute**:
   ```bash
   PYTHONPATH=. aura phase --config config/clinical_gold_rsi.yaml --phase clinical
   ```
   - CLI writes summary YAML + full `PhaseResult` JSON under `logs/phase_runs/clinical_<timestamp>.json`.
3. **Analyze Stability**:
   ```bash
   python scripts/make_clinical_report.py --input logs/phase_runs/clinical_<timestamp>.json
   ```
   - Report classifies strategies as `stable / fragile / trash` based on dispersion across variants and summarizes PnL bands.
4. **Decide** – promote only strategies marked stable or with acceptable dispersion + guardian behaviour; the markdown report highlights guardian veto patterns and risk violations to review before live/paper promotion.

## Housekeeping
- Commit configs/reports that influenced decisions.
- Append `lab_log.txt` with milestones for traceability (format already in repo).
- Use `scripts/make_backtest_report.py` + `scripts/make_clinical_report.py` outputs as artefacts when discussing results with stakeholders.
