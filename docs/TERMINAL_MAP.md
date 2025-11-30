# TERMINAL MAP

## Phase A · Terminal Group 1 – Genesis of Reality
- Infrastructure / config spine → `aura/core/` (`config.py`, `id_factory.py`, `time_utils.py`)
- Data Sanitization (Cerberus) → `aura/data/cerberus.py`
- Data Ingestion → `aura/data/ingest.py`
- ATLAS Store → `aura/data/atlas_store.py`

## Phase B – Great Processing & First Awakenings (Future)
- Feature engines and research pipelines → `engines/`, `research/`
- Visual Scanner, News/Macro context, programmatic decoders.

## Phase C – Alpha Factory in Production & Higher Consciousness (Future)
- Productionized research/live workflows → `research/`, `live/`, `risk/`, `metrics/`
- Guardian, Janus, Prometheus enforcing risk and reconciliation.

## Phase C – Distribution (Future)
- Terminal C.4.1: Signal Distributor / Telegram Bridge
  - Separate adapter service consuming `Signal` events.
  - Pushes formatted messages to Telegram, Discord, and other channels.
  - Not implemented in `aura_v1`.
