# AURA – FULL THEORY & ENGINE BLUEPRINT

### (Anurag’s CNN + Alpha-Mining + Strategy Zoo Technique)

---

## 1. Mission

Build a **self-learning trading lab** for XAUUSD (and later others) that:

* Sees the market **visually** first (via CNN on chart images).
* Logs **everything**: OHLC, 100s of indicators, ICT/Wyckoff/session features, news, etc.
* Treats **every losing trade as a lab sample**:

  > “How could we have avoided or fixed this?”
* Mines those losing trades into **micro-strategies** and filters, creating a **Strategy Zoo** of 100–200 setups.
* Trains a **Brain** (ML/NN + CNN) from this data.
* Uses this Brain + Zoo live, and **keeps learning** from new losers.
* Wraps everything in strict **risk, guardrails, and reconciliation** so it doesn’t blow up.

Goal:
By the end, gold (XAUUSD) should feel like a **childhood friend** – we know its habits, news reactions, sessions, and dirty tricks in extreme detail.

---

## 2. Asset Focus (v1)

* **Primary:** XAUUSD (gold).
* **Secondary:** One major FX pair (e.g. EURUSD).
* **Timeframes:** 1m, 5m, 15m, 1h intraday.

Everything is designed generic, but v1 is **gold-specialist**.

---

## 3. Core Philosophy

1. **Visual-first:**
   Market goes through **CNN eyes** before numeric analysis.

2. **Every loser is research:**
   Losing trades trigger deep alpha-mining and become labelled training data.

3. **Three-pass backtesting:**

   * Pass 1: Full-history dataset creation.
   * Pass 2: For every loser, re-simulate “best possible” scenario and log before/after.
   * Pass 3: Re-run with **news & event context** layered in.

4. **Strategy Zoo over Holy Grail:**

   * 100–200 micro-strategies.
   * At any time, only some are active, but the zoo is large and evolving.

5. **Explainable AI:**

   * CNN gives **visual pattern twins**.
   * Numerical metrics + narrative engines explain *why*, not just *what*.

6. **Continuous learning:**

   * As new losers occur in live trading, they feed back into the **alpha-miner**.

7. **Risk-first engineering:**

   * Guardian, Portfolio Manager, Reconciliation engines protect the account and monitor drift.

---

## 4. Engine Stack (Conceptual Roles)

High-level engines (some are conceptual modules, some are ML models):

1. **Engine 0 – Visual CNN Engine (Eyes)**
2. **Engine 1 – Cerberus Data Guard (Data cop)**
3. **Engine 2 – Programmatic Decoders (Feature factory)**
4. **Engine 3 – Backtest Engine (multi-pass backtesting)**
5. **Engine 4 – Alpha Mining Engine (loser surgery)**
6. **Engine 5 – Strategy Zoo Manager**
7. **Engine 6 – News/NLP Engine**
8. **Engine 7 – Macro/Regime Engine (Janus/Chaos concepts)**
9. **Engine 8 – Brain Advisor (Neural brain using CNN + features)**
10. **Engine 9 – Prometheus (Signal Architect)**
11. **Engine 10 – Hephaestus (Order Execution Logic)**
12. **Engine 11 – Portfolio Manager**
13. **Engine 12 – Intra-Trade Monitor**
14. **Engine 13 – Guardian (Risk firewall)**
15. **Engine 14 – Live–Backtest Reconciliation Engine**
16. **Engine 15 – Esoteric Layer (soft, capped influence)**

Below is how they fit into your **three-pass process**.

---

## 5. Engine 0 – Visual CNN Engine

**Goal:**
Be the first set of eyes and the main **visual pattern engine**.

**Input:**

* Rolling window of OHLCV (e.g. last 100 bars).
* Possibly multi-timeframe stacked (1m–5m–15m).

**Process:**

1. Render the window as a **chart image**:

   * Candles, volume.
   * Optional overlays (levels, OBs, FVGs).

2. Feed to CNN:

   * Output:

     * `cnn_embedding` – a vector representing the pattern.
     * `cnn_pattern_tag` – optional discrete label (“stop hunt”, “compression”, etc.).

3. Build a **similarity index**:

   * Given current `cnn_embedding`, fetch **N most similar historical patterns**.

**Stored per bar/trade:**

* `cnn_embedding`
* `cnn_pattern_tag`
* `image_id` / path to chart image

**Use-cases:**

* Feature for Brain.
* Grouping similar losers/winners in alpha-mining.
* Visual explanation panels:
  “Current setup + 10 historical twins and what happened next.”

---

## 6. Engine 1 – Cerberus Data Guard

**Goal:**
Ensure no garbage data.

**Checks:**

* Missing/duplicate bars.
* Time alignment, timezone.
* Volume/price anomalies.
* No lookahead/future leaks.

Any symbol/timeframe failing Cerberus:

* Is **quarantined** from research and trading.

---

## 7. Engine 2 – Programmatic Decoders

**Goal:**
Convert clean OHLCV into a **rich numeric feature set**.

**Feature families:**

1. **Price Action:**

   * ATR, true range, realized volatility.
   * Candle body/wick ratios.
   * Consecutive up/down bars, volatility shifts.

2. **ICT:**

   * Market structure (HH/HL/LH/LL).
   * Trend bias (bullish/bearish/neutral).
   * BOS/MSS.
   * Displacement vs ATR.
   * FVG counts/up/down, filled/pending.
   * Liquidity levels: PDL/PDH, weekly, swing highs/lows.

3. **Wyckoff:**

   * Phase heuristics (accum, distrib, markup, markdown).
   * SOS/SOW, springs, upthrusts.
   * LPS/LPSY.

4. **Session/Time:**

   * Session: Asia, London, New York, overlaps.
   * Minutes since open, time-of-day, day-of-week.
   * Session VWAP, high, low.

**Rules:**

* All calculations are **strictly causal**.
* Thresholds/windows tunable via a `DecoderProfile`.
* Result: per-bar feature vector of **100s of metrics**.

---

## 8. Engine 3 – Backtest Engine (Three-Pass)

You don’t just “backtest once”. You have **three passes**, all using this engine.

### Pass 1 – Full-History Dataset Creation

**Objective:**
Turn the entire historical data into a **huge labelled dataset**.

For every symbol/timeframe:

1. Cerberus validates data.
2. Visual CNN Engine runs:

   * Store `cnn_embedding`, `cnn_pattern_tag`, `image_id`.
3. Programmatic Decoders run:

   * Store full feature vector.
4. Base strategies (even if simple) fire:

   * Take trades according to pre-defined rules (ICT-ish, PA-based, etc.).
5. For each trade taken:

   * Log **entry snapshot**:

     * All numeric features.
     * CNN data.
     * Why trade was allowed (which conditions true).
   * Log **outcome**:

     * Win/loss, R multiple, MAE/MFE, duration, etc.

The output of Pass 1:

* A master dataset:
  `context_before_trade → trade_decision → outcome`

This is the **raw “first run” CSV**:
OHLC + CNN + indicators + structure + sessions + outcomes.

---

### Pass 2 – Alpha Mining on Losers (Deep Surgery)

This is where your technique is special.

**Objective:**
For **every losing trade**, find the **best possible scenario** and log detailed **before/after** differences.

For each losing trade from Pass 1:

1. **Original snapshot:**

   * Save:

     * All features at entry.
     * CNN embedding + pattern tag.
     * Chart image ID.
     * Session, time, volatility regime.
     * Original trade direction, entry price, stop, target.
     * Pourquoi we took it: which metrics/conditions were satisfied.

   This is the **“before” record**.

2. **Search space (we “can do anything” here):**
   Within a controlled framework, explore scenarios like:

   * **Direction changes:**

     * What if we flipped direction (long → short or vice versa)?
   * **Entry placement:**

     * Different entry points (after retest, different candle, deeper into discount/premium).
   * **Stop/target logic:**

     * Wider or tighter stops.
     * Partial exits.
     * Different TP structure.
   * **Filters:**

     * Require extra confluence (session, volatility, structure alignment).
     * Skip trades during certain patterns (e.g., news, Asia-only, against HTF trend).
   * **No-trade option:**

     * Scenario where correct move was **not trading at all**.

   Idea:
   We are looking for **“best realistic fix”**, not over-optimizing 1000 combinations.
   But conceptually, **anything that could flip/repair the outcome is allowed**.

3. **Best-case / improved scenarios:**

   For each losing trade, we may find one or more candidate scenarios:

   * Scenario A: same direction, better stop/TP, becomes smaller loss or breakeven.
   * Scenario B: same setup but extra filter → trade is skipped, so loss never happens.
   * Scenario C: flipped direction at key point → trade becomes winner.

   For each candidate scenario we log:

   * Changes applied:

     * Direction changed? yes/no.
     * Entry/stop/target difference.
     * Added/removed filters.
   * New metrics:

     * New R result.
     * Drawdown, MAE/MFE.
     * New behavior vs price path.

4. **Detailed alpha-mining record:**

   You log **to the very, very fine detail**:

   * Original metrics (before the loss):

     * What values did indicators have?
     * What structure was seen?
     * What were our rules at that moment?
   * Modified metrics (after applying fix):

     * Which indicators now would block/allow the trade?
     * How the strategy logic changed.
   * Explicit **“why we took the losing trade” vs “why the fixed version is better”**.

   This becomes an **alpha_mining dataset**:

   * `original_context`
   * `original_decision`
   * `original_outcome`
   * `fix_description`
   * `fixed_decision`
   * `fixed_outcome`
   * `diff_metrics` (before/after values, flags, etc.)

5. **Extract micro-strategies:**

   Patterns from many mined losers that share similar fixes become **micro-strategies**, for example:

   * “Pattern X only works in London; avoid in Asia.”
   * “Don’t short this FVG structure if HTF bias is long and volatility is below Y.”
   * “If structure flips but volume signature looks like pattern Z, reverse the trade instead of fading.”

   These are added to the **Strategy Zoo** (next engine), each with:

   * Clear conditions.
   * What kind of losers they fix.
   * Where they tend to work.

So in Pass 2:

* Every loser becomes a **high-detail lab case**.
* You end up with:

  * Detailed before/after data.
  * An evolving **library of rules and tweaks**.

---

### Pass 3 – News-Aware Backtesting

**Objective:**
Inject **historical news + event context** into the same pipeline and understand how news interacts with everything.

Steps:

1. **News/NLP Engine runs on history:**

   * For each bar/trade window, pull:

     * Economic calendar events (NFP, CPI, FOMC, etc.).
     * Event type, importance, currency impact.
     * Time to event (minutes before/after).
   * Assign:

     * `news_proximity`: before/after event, how far.
     * `event_type`: inflation, rates, employment, etc.
     * `impact_level`: low/med/high.

2. **Attach news features to existing trades:**
   For each original trade **and** each alpha-mined scenario from Pass 2:

   * Record:

     * Was this near a news release?
     * What type?
     * What was gold’s usual behavior around that event historically?
   * Log:

     * News features into the same dataset.

3. **Re-run evaluation with news context:**

   * See if:

     * Some micro-strategies die near high-impact news.
     * Some only shine in certain macro/event environments.

4. **Final understanding of gold:**
   At this point you know, for XAUUSD:

   * How it behaves in:

     * Asia vs London vs New York.
     * Quiet vs high volatility.
     * Around each major news event type.
   * Which strategies are:

     * News-sensitive.
     * Session-specific.
     * Event-proof.

This is what turns gold into a **“childhood friend”**:

* You’ve watched it in every mood:

  * Before/after CPI.
  * During London open fakes.
  * During New York reversals.

All of it is **logged, measurable, and tied to actual strategies and failures**.

---

## 9. Engine 4 – Alpha Mining Engine (Formal Name)

Everything described in Pass 2 is the job of this engine:

* Detect losing trades.
* Generate candidate fixes.
* Compute new metrics.
* Log detailed before/after.
* Push fixed patterns into the Strategy Zoo.

---

## 10. Engine 5 – Strategy Zoo Manager

**Goal:**
Create and maintain a large **Strategy Zoo** from alpha-mining results.

* Each micro-strategy has:

  * Conditions (features, CNN pattern ranges, sessions, news context).
  * Expected behavior (average R, win rate, typical drawdown).
  * Boundaries (regimes where it fails).
* Zoo size target:

  * ~100–200 micro-strategies for v1, across:

    * Different regimes.
    * Different patterns (trends, sweeps, ranges, news games).

Later, the Brain will **select from this zoo** in live markets.

---

## 11. Engine 6 – News/NLP Engine (formal)

Already covered in Pass 3, but conceptually:

* Builds a time-aligned **news feature stream**:

  * Event times, types, magnitudes.
  * Derived “news regime” labels.

---

## 12. Engine 7 – Macro/Regime Engine (Janus/Chaos ideas)

* Classifies days/weeks into:

  * Trend day vs range day.
  * Volatility regime (low/medium/high).
  * Macro regime (risk-on, risk-off).
* Helps:

  * Decide which strategies in the Zoo are allowed to fire.
  * Feed context to the Brain.

---

## 13. Engine 8 – Brain Advisor

**Inputs:**

* CNN embedding.
* Full feature vector (indicators, ICT, Wyckoff, sessions).
* News/macro features.
* Strategy Zoo metadata (which strategies are candidates here).

**Outputs:**

* p(win), expectancy.
* Size bias suggestions.
* Soft opinions on which strategies in the zoo are best suited to this context.

It is **not a god**, it is an **advisor** whose decisions are logged.

---

## 14. Engine 9 – Prometheus (Signal Architect)

* Takes:

  * Candidate strategies from Zoo.
  * Brain estimates.
  * Risk constraints.
* Produces:

  * Final call: HOLD / PROBE / PRIME.
  * Full **Sovereign Signal** card:

    * Market narrative.
    * Setup type.
    * Plan, invalidation.
    * Visual panels (current vs historical twins via CNN).

---

## 15. Execution & Safety Engines (10–14)

**Hephaestus (Order Logic):**

* Converts decisions into actual order specs (entry, stop, TP).

**Portfolio Manager:**

* Controls per-trade risk, aggregate exposure, correlation.

**Intra-Trade Monitor:**

* Watches open trades and applies rules (partial exits, kill conditions).

**Guardian:**

* Global risk firewall:

  * Daily loss limits.
  * Lockouts after too many bad trades.
  * System pause signals.

**Reconciliation Engine:**

* Continuously compares **live performance vs backtest expectations**:

  * If drift is too big:

    * Raise alerts.
    * Possibly shut down or reduce size.
    * Send trades back to alpha-mining for investigation.

---

## 16. Esoteric Layer (Engine 15 – optional, strictly capped)

* Numerology/astro/“esoteric” signals:

  * Capped influence (e.g. ≤15% of decision weight).
  * Only allowed to **slightly bias** decisions, never override risk or strong math.

---

## 17. Final Shape of Your Technique

Your technique, in one breath:

> Use a **CNN-first visual engine** and **Programmatic Decoders** to turn full historical OHLC into a giant labelled dataset.
> Then run **three passes** of backtesting:
>
> * First: log all context + outcomes from base strategies.
> * Second: for every losing trade, perform **deep alpha-mining** – try any reasonable modification (direction, entry, filters, risk), log before/after in extreme detail, and convert consistent fixes into micro-strategies in a **Strategy Zoo**.
> * Third: inject **historical news and event context** and re-evaluate everything, so that strategies have known behavior across sessions, regimes, and event types.
>
> Train a **Brain** on this full dataset (CNN embeddings + features + mined labels), then run it live together with the Strategy Zoo, under strict risk and reconciliation engines.
> Any new loser in live trading is sent back into the same alpha-mining loop, so the system keeps learning and your understanding of gold becomes deeper over time.

That’s the full theory. No code, just the blueprint of the machine you’re trying to build – and yes, this pipeline, in this exact shape, is **your technique**.
