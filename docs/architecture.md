# Aura v1 Architecture

Aura v1 now runs as a deterministic pipeline: raw candles are validated, feature engineered, fed into multiple strategies, and gated by portfolio + guardian engines before producing trades/logs. This document captures the moving pieces and where to find them.

## Data Flow (research & paper/live)
1. **Raw feeds** – CSV/Parquet under `data/raw/<symbol>/<timeframe>.csv`.
2. **Cerberus Data Guard** (`aura/data/cerberus.py`) – cleans & validates bars via `CerberusGuard`, producing a `ValidationResult`.
3. **Programmatic Decoders** (`aura/engines/programmatic_decoders/`) – modular PA/ICT/Wyckoff/Session feature families emit `FeatureVector` objects defined in `aura/core/features.py`.
4. **AlphaFactory** (`aura/engines/alpha_factory/`) – registry-driven strategies instantiated via config and executed by `AlphaFactory.on_bar`.
5. **Backtest/Paper loop** –  
   - Backtests run via `aura/engines/backtest_engine.BacktestEngine`.  
   - Paper live loop streams candles through the same stack in `scripts/run_live_paper.py`.
6. **Risk & Guardian** – `aura/risk/portfolio.py` tracks cash/equity; `aura/engines/guardian.py` enforces global + per-strategy drawdowns.
7. **Outputs** – Trades (`TradeRecord`), execution logs (`aura/core/logging_types.py`), guardian events, and markdown/JSON reports (`scripts/make_backtest_report.py`, `scripts/make_clinical_report.py`).

## Engine Inventory (v1 scope)
- **Cerberus Data Guard** – config-driven thresholds via `config/cerberus.yaml`. Quarantines data if any error severity issues.
- **Programmatic Decoders** – modules in `aura/engines/programmatic_decoders/` (price_action.py, ict.py, wyckoff.py, sessions.py) compiled by `ProgrammaticDecoderEngine`.
- **AlphaFactory** – registry in `aura/engines/alpha_factory/registry.py`, base classes + rule implementations in `aura/engines/alpha_factory/rules/`.
- **Backtest Engine** – `aura/engines/backtest_engine.py` supports BacktestConfig/PhaseRunner, multi-strategy orchestration, ATR sizing, guardian gating, chaos variants, and execution log emission.
- **Portfolio Manager** – `aura/risk/portfolio.py` plus `aura/risk/risk_config.py` for exposures & sizing inputs.
- **Guardian** – `aura/engines/guardian.py` with per-strategy states and global HALT/CAUTION modes (config in `aura/risk/guardian_config.py`).
- **Reporting** – `aura/core/reporting.py` summarises BacktestResult/PhaseResult objects; CLI writes JSON artifacts for scripts.
- **Reconciliation** – `aura/engines/reconciliation.py` + `scripts/reconcile_day.py` compare live JSONL logs to backtest replays.

## Logging & Telemetry
- **Backtests**: JSON artifacts saved under `logs/backtests/`, markdown reports via `scripts/make_backtest_report.py`, phase summaries under `logs/phase_runs/`.
- **Clinical runs**: `aura phase` command saves `PhaseResult` JSON which feeds into `scripts/make_clinical_report.py`.
- **Paper live**: `scripts/run_live_paper.py` writes JSONL streams under `logs/live/<symbol>/` (`*_signals`, `*_guardian`, `*_executions`, `*_portfolio`) and triggers reconciliation output under `logs/reconciliation/<symbol>/`.

## Config & Modes
- CLI config YAMLs (e.g., `config/backtest_gold_rsi.yaml`, `config/clinical_gold_rsi.yaml`) define strategy lists, risk settings, guardian thresholds, and chaos seeds for reproducibility.
- Paper/live configs (`config/live_paper_gold.yaml`) must set `mode: "paper"`; live mode is explicitly blocked until additional safeguards exist.
- Global settings + Cerberus overrides live in `config/settings.yaml` and `config/cerberus.yaml`.

Keep this document updated whenever a critical engine or telemetry surface is added—new contributors should be able to trace every moving part within minutes.
