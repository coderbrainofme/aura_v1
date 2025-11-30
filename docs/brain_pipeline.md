# Brain Advisor Pipeline (v1)

Goals:
- Build supervised samples from Aura backtests (multi-strategy GOLD runs).
- Train a calibrated probability-of-win model that only advises size/participation.
- Surface outputs to the execution engines in advisory-only mode.

## Dataset Schema
Source: `BacktestResult` JSON artifacts saved by `aura backtest/phase`.
Builder: `aura/brain/dataset_builder.py` + CLI `scripts/build_brain_dataset.py`.

Core columns (per executed trade):

| Column | Type | Description |
| --- | --- | --- |
| `trade_id` | str | `TradeRecord.signal_id` |
| `timestamp_entry/exit` | datetime | bar times |
| `strategy_name` | str | derived from signal meta |
| `side` | str | long/short |
| `holding_minutes` | float | time in market |
| `pnl` | float | quote PnL |
| `r_multiple` | float | pnl / risk_per_trade_cash |
| `win_flag` | int | 1 if pnl > 0 |
| `signal_confidence/reason` | float/str | from strategy |
| `guardian_state/consecutive_losses/size_multiplier` | str/int/float | Guardian snapshot at entry |
| `portfolio_equity/drawdown/open_positions/max_equity` | float/int | Portfolio snapshot |
| `dataset_split` | str | discovery/clinical/test tag |
| `chaos_variant` | int | from BacktestConfig.seed |
| `feat__<name>` | mixed | Flattened decoder features (`pa.*`, `ict.*`, `wyckoff.*`, `time.*`) |

Command example:
```bash
PYTHONPATH=. python scripts/build_brain_dataset.py logs/backtests/XAUUSD_1m_*.json --output data/brain/gold_discovery.parquet --split-label discovery
PYTHONPATH=. python scripts/build_brain_dataset.py logs/phase_runs/clinical_*.json --output data/brain/gold_clinical.parquet --split-label clinical
```

## Data Splits
Strict chronological ranges (XAUUSD only):
- Discovery/Training: 2022-01-01 → 2023-09-30 (multiple backtests).
- Clinical/Validation: 2023-10-01 → 2023-12-31 (PhaseRunner chaos variants).
- Hold-out/Test: 2024-01-01 → 2024-04-30 (latest runs or paper logs).

Training script consumes the merged dataset and slices by `timestamp_entry`:
```bash
PYTHONPATH=. python -m scripts.train_brain_gold --config config/brain_gold_train.yaml
```

`config/brain_gold_train.yaml` defines dataset path, split boundaries, feature patterns, optimizer settings, and output locations.

## Model
- **Family**: lightweight logistic regression trained via gradient descent (numerical features only). No external ML deps required.
- **Inputs**: decoder feature columns selected via `feature_patterns` (pa./ict./wyckoff./session). Guardian/portfolio stats can be added as new columns.
- **Outputs**: calibrated `p(win)` probabilities, stored as a JSON blob with weights/means/stds plus ONNX placeholder (actual export attempted when converters exist).
- **Metrics**: printed per split (train/val/test) and written to `brain_gold_meta.json` alongside calibration bins.

## Evaluation
- Run robustness checks via `python -m scripts.eval_brain_gold --config config/brain_gold_eval.yaml`.
- The evaluator loads the dataset + trained model and reports:
  - Metrics per time window (e.g., 2022/2023/2024), including bucketed R-multiples.
  - Per-strategy metrics to highlight where Brain is useful vs noisy.
  - Chaos variant breakdowns (if available) and perturbation sensitivity tests.
  - A recommendation flag (`logging_only`, `selective`, `all_strategies`).
- Reports are saved to `reports/brain_gold_eval.json` and `.md` for easy review.

## Advisor Integration
- Module `aura/brain/advisor.py` loads trained pipeline + metadata.
- `BrainAdvisor.advise(row)` returns `Advisory(prob_win, size_bias, skip)` using thresholds: `skip <0.3`, `size_down <0.4`, `size_up >0.65` (configurable).
- Integration plan:
  1. Backtest/Live loops already capture feature snapshots + guardian/portfolio state in `TradeRecord.context`.
  2. When a `SovereignSignal` fires, build the row dict and call advisor.
  3. Start in **advisory-only** mode (log recommendations alongside trades).
  4. Once calibrated, apply size multipliers only (0.5/1.0/1.5). Guardian retains veto authority; Brain never reverses direction.

## Evaluation Checklist
- Classification metrics: ROC AUC, Brier score, calibration plot per split.
- Size-tier sanity: compute hypothetical PnL if trades follow Brain size advice (skip/size-down/up) vs baseline.
- Drift monitoring: during paper/live loops log `prob_win` and realized `win_flag`; periodically recompute calibration.
