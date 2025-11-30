## Included in v1 (S0 – Phase A · Mission 1 & 2)
- Core domain types and enums (immutable candles, signals, trades already defined).
- Config spine: `config.py`, `id_factory.py`, `time_utils.py`.
- ATLAS v1: ingestion (CSV/Parquet), Cerberus data guard, filesystem-based `AtlasStore`.
- Hooks for online data/alerts: TwelveData client scaffold, Telegram notifier.
- Documentation in `docs/` to align future work.

## Explicitly NOT included in v1
- Live trading and broker integrations.
- GUARDIAN behavioral logic and portfolio management.
- CNN Visual Scanner and News/NLP engines.
- Portfolio Manager, Janus, Prometheus.
- Web/desktop/mobile UI layers.
- Telegram/Discord/bot integrations (reserved for separate adapter services later).
