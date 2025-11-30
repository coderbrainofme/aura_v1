# Strategy Catalog (v1)

Aura v1 ships with a small set of deterministic rule strategies registered in `aura/engines/alpha_factory/rules/`. Each emits `SovereignSignal` objects consumed by the backtester/live loop. This catalog documents purpose, logic, and caveats.

## RSI Mean Reversion (`rsi_mean_reversion`)
- **Module**: `aura/engines/alpha_factory/rules/rsi_mean_reversion.py`
- **Idea**: Fade extremes on 1-minute GOLD bars using configurable RSI bands.
- **Signal**:  
  - `long` if `pa.rsi < rsi_oversold`, `short` if `pa.rsi > rsi_overbought`.  
  - Confidence scales with distance from 50.
- **Notes**: Baseline probe; keep ATR-based stops small and rely on Guardian to cap drawdowns.

## ICT Liquidity Sweep + FVG Retest (`ict_liquidity_fvg`)
- **Module**: `rules/ict_liquidity_fvg.py`
- **Idea**: After a liquidity grab + displacement that leaves a fair value gap, enter on the same bar to ride continuation.
- **Signal**: Requires matching sweep + FVG direction, displacement ≥ `min_displacement_vs_atr`, gap size ratio above threshold.
- **Notes**: Sensitive to decoder accuracy; tune thresholds per symbol/timeframe via strategy params.

## Wyckoff Spring / Upthrust (`wyckoff_spring_upthrust`)
- **Module**: `rules/wyckoff_spring_upthrust.py`
- **Idea**: Detect “spring” (accumulation) vs “upthrust” (distribution) behaviour using Wyckoff flags + candle anatomy.
- **Signal**: Long on springs (accumulation + low-volume test + bullish pin); short on upthrusts. Confidence boosted by SOS/SOW + volume shift.
- **Notes**: Works best during range-bound regimes; session filters can be layered in config.

## Trend + Pullback (`trend_pullback`)
- **Module**: `rules/trend_pullback.py`
- **Idea**: Trade with positive momentum when price pulls back into discount/premium zones.
- **Signal**: Uses `pa.momentum_10_period` plus `pa.close_pos_in_range`, requires trend strength above `trend_threshold`.
- **Notes**: Designed for HTF momentum alignment; set `pullback_zone` tighter for shorter timeframes.

## Session Open Scalper (`session_open_scalper`)
- **Module**: `rules/session_open_scalper.py`
- **Idea**: Target volatility at London/NY opens with configurable mode (mean reversion vs breakout).
- **Signal**:  
  - **Mean-reversion** mode uses RSI bands inside an entry window after session open.  
  - **Breakout** mode waits for engulfing candles with elevated `pa.candle_size_vs_atr`.
- **Notes**: Constrain to active sessions (`time.session`) and track slippage; pair with Guardian per-session caps.

### Adding New Strategies
1. Create a rule module under `aura/engines/alpha_factory/rules/`.
2. Implement a class deriving from `BaseStrategy` returning `SovereignSignal` objects.
3. Register it via `register_strategy("strategy_name", StrategyClass)`.
4. Add unit tests (see `tests/engines/test_alpha_strategies.py`) and update this catalog with behaviour + assumptions.
