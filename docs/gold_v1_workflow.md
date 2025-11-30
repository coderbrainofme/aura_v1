# GOLD v1 Workflow

This document describes how to exercise the GOLD specialist stack end-to-end.

## 1. Brain OFF vs ON experiment

```
aura gold-brain-ab-experiment --config-off config/backtest_gold_brain_off.yaml \
    --config-on config/backtest_gold_brain_on.yaml \
    --out reports/gold_brain_ab_experiment.json
```

Each config defines discovery and clinical windows. The command runs both, aggregates
per-strategy metrics, and writes a JSON report.

## 2. Inspect the frozen profile

```
aura gold-profile --config config/gold_v1_profile.yaml
```

Prints enabled strategies, risk, guardian, brain settings, and the holdout window.

## 3. Holdout test

```
aura gold-holdout --config config/gold_v1_profile.yaml \
    --out reports/gold_holdout_result.json
```

Runs the profile on the holdout dates, emitting summary metrics and the equity curve.

## 4. Daily paper-live + reconciliation

```
aura gold-live-paper --config config/live_paper_gold.yaml --date 2024-01-05

# Run paper + reconciliation in one go

aura gold-paper-reconcile \
    --live-config config/live_paper_gold.yaml \
    --recon-config config/reconcile_gold.yaml \
    --date 2024-01-05 \
    --out reports/gold_paper_recon_2024-01-05.json
```

`config/live_paper_gold.yaml` is locked to `mode: "paper"`. Attempting to switch to
`live` raises an error because real execution plumbing has not been implemented.

## 5. Brain dataset/model workflow

1. `python -m scripts.make_brain_dataset --config config/brain_gold_dataset.yaml`
2. `python -m scripts.train_brain_gold --config config/brain_gold_train.yaml`
3. `python -m scripts.eval_brain_gold --config config/brain_gold_eval.yaml`

The resulting model (default `models/brain_gold.json`) is referenced inside all of the
GOLD configs. The BrainAdvisor only modulates size (no direction flips) and can be
ran in `off`, `advice`, or `size_bias` modes.

## 6. Safety guardrails

- Paper mode is mandatory until the daily paper+reconciliation ritual is stable.
- Guardian remains the ultimate authority; Brain hints can shrink size but never
  override a HALT or CAUTION state.
- All configs root at `config/gold_v1_profile.yaml`—adjust there and propagate.
- Logs land inside `logs/live/XAUUSD/` and `logs/reconciliation/XAUUSD/` for audit.
- Decoder/visual config:
  - `config/decoder_profiles.yaml` holds feature thresholds; override via `AURA_DECODER_PROFILE_PATH` if needed.
  - `AURA_VISUAL_OUTPUT_DIR` controls where CNN-rendered chart snapshots are stored for reconciliation/brain training.
  - To speed up runs but keep embeddings, set `AURA_VISUAL_SAVE_IMAGES=0` (or leave `AURA_VISUAL_OUTPUT_DIR` unset) to skip PNG rendering while still logging CNN vectors + metadata.
