# Project Aura_v1

## Project Overview

Project Aura_v1 is an AI-powered trading research and mentorship engine. The core philosophy is to "sell mastery, not magic," with a strong emphasis on disciplined research, probabilistic reasoning, and repeatable processes. The system is designed for offline research and backtesting, with a primary focus on XAUUSD (Gold).

The project follows a phased approach:
- **Phase A (current):** Foundational infrastructure, including a data pipeline (ATLAS) and core utilities.
- **Phase B:** Feature generation, model training (CNN, NLP), and codifying programmatic decoders (ICT, Wyckoff).
- **Phase C:** Full strategy forge with advanced risk management, live trading, and reconciliation.

The long-term vision includes a "three-pass backtesting" system, a "Strategy Zoo" of micro-strategies derived from analyzing losing trades, and a "Brain" (ML/NN + CNN) to advise on trading decisions.

**Key Technologies:**
- Python 3.10+
- Pydantic for data modeling
- PyYAML for configuration
- Pandas for data manipulation

## Building and Running

1.  **Setup the environment:**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

2.  **Install dependencies:**
    ```bash
    pip install -e .
    ```

3.  **Configure the environment:**
    Copy `.env.example` to `.env` and customize the paths if necessary.

4.  **Running the system:**
    The project is a library and does not have a single entry point for running. To use the system, you need to create your own Python scripts to perform tasks like data ingestion, validation, and backtesting.

    **Example (conceptual):**
    ```python
    from aura.data.ingest import your_ingestion_function
    from aura.data.cerberus import validate_candles
    from aura.data.atlas_store import AtlasStore

    # 1. Ingest data
    raw_candles = your_ingestion_function("path/to/your/data.csv")

    # 2. Validate data
    cleaned_candles, issues = validate_candles(raw_candles)
    if issues:
        print("Data quality issues found:", issues)

    # 3. Store data
    store = AtlasStore()
    store.save_candles("XAUUSD", "1h", cleaned_candles)
    ```

## Development Conventions

- **Configuration:** The project uses a layered configuration system. Base settings are defined in `config/settings.yaml` and can be overridden by environment variables (prefixed with `AURA_`) or a `.env` file.
- **Data Validation:** The `Cerberus` data guard (`aura/data/cerberus.py`) is used to validate all incoming data. It checks for gaps, outliers, and other inconsistencies.
- **Data Storage:** The `AtlasStore` (`aura/data/atlas_store.py`) provides a filesystem-based storage solution for candle and feature data.
- **Code Style:** The code follows standard Python conventions (PEP 8). Type hints are used extensively.
- **Modularity:** The project is highly modular, with clear separation of concerns between data, core logic, and future components like AI engines and risk management.
