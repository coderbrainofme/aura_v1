# Project Aura_v1

Project Aura_v1 is an AI-powered trading research & mentorship engine. The philosophy is simple: **we sell mastery, not magic**. Version 1 focuses on backtesting and research for the GOLD_Specialist (XAUUSD) using a clean, local-first data spine, with hooks for online ingestion (TwelveData) and Telegram notifications.

## Core Concepts
- **Two-Phase Alpha Factory** – Discovery (Phase 1) then Clinical Trial (Phase 2) with multiple out-of-sample windows.
- **ATLAS** – Data ingestion, validation, storage, and (later) feature engineering.
- **ORACLE** – Alpha generation and signal logic (future work in v1+).
- **GUARDIAN** – Risk and behavioral layer (future).
- **SYMBIONT** – User/mentor bridge (future UI and integrations).

## v1 Focus (S0 – Phase A · Mission 1 & 2)
- Config spine (`config.py`, `id_factory.py`, `time_utils.py`).
- ATLAS v1: local CSV/Parquet ingestion, Cerberus data guard, filesystem `AtlasStore`.
- Core domain types (immutable candles, signals, events already defined).
- Documentation to keep future contributors aligned.

## Setup
1. Create and activate a virtual environment (example):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -e .
   ```
   (or `pip install .` if you prefer non-editable).
3. Copy `.env.example` to `.env` and adjust paths if needed (optional).
4. Run your own data ingestion/validation scripts using the provided modules.

## Online Inputs & Notifications
- **TwelveData** – Config scaffolding (`twelvedata` settings) and `aura/data/twelvedata_client.py` for future live pulls into ATLAS.
- **Telegram** – Config scaffolding (`telegram` settings) and `aura/engines/telegram_notifier.py` for sending signals/trade notices.

## Future Signal Distribution
Signals will later be emitted as `Signal` domain objects and can be delivered through Telegram/Discord adapters. Live trading is still out-of-scope for v1; current focus is research/paper-trading.

## Repository Layout (relevant)
- `aura/core/`: config spine and time/id utilities.
- `aura/data/`: ingestion, validation (Cerberus), Atlas filesystem store.
- `aura/sim/`: lightweight paper-trading utilities.
- `config/`: YAML settings, logging config, env template.
- `docs/`: philosophy and architecture guidance for later phases.
- `scripts/run_gold_paper_trader.py`: quick RSI-based gold paper-trading runner.

## Philosophy
Probabilistic framing over promises, multiple OOS / chaos tests, and disciplined data hygiene. The system should make research reproducible and extendable beyond GOLD when needed.
