# GODS PLAN SUMMARY (Aura_v1)

## Vision
Aura_v1 is an AI trading mentor: disciplined research, probabilistic reasoning, and repeatable processes. We sell mastery, not magic. The system is built to keep data hygiene first, validate rigorously, and graduate signals only after clinical-style trials.

## Key Engines (Overview)
- **ATLAS (Data + Features):** ingestion, validation (Cerberus), storage (AtlasStore), later feature pipelines.
- **Programmatic Decoders:** ICT, Wyckoff, price action, session logic — codified pattern libraries.
- **Visual Scanner (future):** CNN-based chart/structure recognition.
- **News Engine (future):** FinBERT-style sentiment and macro context.
- **Alpha Factory:** two-phase approach — Phase 1 Discovery (rapid hypothesis) → Phase 2 Clinical Trial (multi-OOS, stress/chaos tests).
- **Guardian / Janus / Prometheus:** risk enforcement, regime awareness, and scenario testing layers.
- **Socratic / Hephaestus:** research assistance and automation helpers.
- **Live–Backtest Reconciliation:** continuous drift checks between historical sims and forward/live behavior.

## Emphasis
- Multiple out-of-sample windows and chaos testing to avoid overfitting.
- Regime awareness and probabilistic framing instead of deterministic claims.
- Clear separation between data hygiene, feature work, alpha generation, and distribution.

## Current Scope (S0)
- Establish the spine: config, ids, time utilities.
- ATLAS v1: local file-based ingestion, Cerberus guard, filesystem store.
- Documentation to anchor future teams before engines and live adapters arrive.
