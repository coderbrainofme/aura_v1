"""
Pass 2 loser surgery: multi-scenario testing per loser with session/killzone context.

Scenarios:
 - tight_sl_tp: SL=0.8*ATR, TP=1.2*SL
 - bias_flip_rsi: flip side if RSI extreme (RSI>70 or RSI<30), SL=1*ATR, TP=1.5*ATR
 - bbp_fade: flip side on BBP extreme (LONG->SHORT if BBP>1.0; SHORT->LONG if BBP<0)
 - dual_fvg_skip: mark as skip if both FVG flags true
 - htf_bias_enforce: skip if ctx_trend not clear (optional)

Saves CSV with all scenarios and whether they would win given forward bars plus session/killzone context if present.
"""
from __future__ import annotations
import argparse
import os
from typing import List, Dict
import pandas as pd


def test_scenarios(loser: pd.Series, feats: pd.DataFrame) -> List[Dict]:
    scenarios = []
    entry = loser["entry_price"]
    atr = loser.get("ctx_atr", loser.get("pa.atr", 0))
    if atr is None or atr == 0:
        return scenarios

    bull_fvg = loser.get("ctx_bull_fvg") or loser.get("ict.bullish_fvg_mitigated", False)
    bear_fvg = loser.get("ctx_bear_fvg") or loser.get("ict.bearish_fvg_mitigated", False)

    # Scenario: dual FVG skip
    if bull_fvg and bear_fvg:
        scenarios.append({"name": "dual_fvg_skip", "side": loser["side"], "sl": None, "tp": None, "skip": True})

    # Scenario: enforce HTF bias skip if ctx_trend missing
    if pd.isna(loser.get("ctx_trend")):
        scenarios.append({"name": "htf_bias_skip", "side": loser["side"], "sl": None, "tp": None, "skip": True})

    # Template A: tight SL/TP
    sl_dist = 0.8 * atr
    tp_dist = 1.2 * sl_dist
    sl = entry - sl_dist if loser["side"] == "LONG" else entry + sl_dist
    tp = entry + tp_dist if loser["side"] == "LONG" else entry - tp_dist
    scenarios.append({"name": "tight_sl_tp", "side": loser["side"], "sl": sl, "tp": tp, "skip": False})

    # Template B: bias flip on RSI extreme
    rsi = loser.get("ctx_rsi")
    if rsi is not None:
        flip = None
        if rsi > 70 and loser["side"] == "LONG":
            flip = "SHORT"
        if rsi < 30 and loser["side"] == "SHORT":
            flip = "LONG"
        if flip:
            sl_dist = 1.0 * atr
            tp_dist = 1.5 * atr
            sl = entry - sl_dist if flip == "LONG" else entry + sl_dist
            tp = entry + tp_dist if flip == "LONG" else entry - tp_dist
            scenarios.append({"name": "bias_flip_rsi", "side": flip, "sl": sl, "tp": tp, "skip": False})

    # Template C: BBP fade
    bbp = loser.get("ctx_bbp")
    if bbp is not None:
        if bbp > 1.0 and loser["side"] == "LONG":
            sl = entry + atr
            tp = entry - 1.2 * atr
            scenarios.append({"name": "bbp_fade", "side": "SHORT", "sl": sl, "tp": tp, "skip": False})
        if bbp < 0.0 and loser["side"] == "SHORT":
            sl = entry - atr
            tp = entry + 1.2 * atr
            scenarios.append({"name": "bbp_fade", "side": "LONG", "sl": sl, "tp": tp, "skip": False})

    results = []
    entry_time = loser["entry_timestamp"]
    idx_arr = feats.index[feats["time"] == entry_time]
    if len(idx_arr) == 0:
        return results
    idx = idx_arr[0]
    fwd = feats.iloc[idx + 1 : idx + 200]

    for sc in scenarios:
        side = sc["side"]
        skip = sc.get("skip", False)
        outcome = None
        if not skip and sc["sl"] is not None and sc["tp"] is not None:
            if side == "LONG":
                hit_tp = (fwd["high"] >= sc["tp"]).any()
                hit_sl = (fwd["low"] <= sc["sl"]).any()
            else:
                hit_tp = (fwd["low"] <= sc["tp"]).any()
                hit_sl = (fwd["high"] >= sc["sl"]).any()
            if hit_tp and not hit_sl:
                outcome = True
            elif hit_sl and not hit_tp:
                outcome = False
            elif hit_tp and hit_sl:
                first_tp_idx = fwd[(fwd["high"] >= sc["tp"]) if side == "LONG" else (fwd["low"] <= sc["tp"])].index.min()
                first_sl_idx = fwd[(fwd["low"] <= sc["sl"]) if side == "LONG" else (fwd["high"] >= sc["sl"])].index.min()
                outcome = first_tp_idx < first_sl_idx
        results.append(
            {
                "entry_time": entry_time,
                "orig_side": loser["side"],
                "scenario": sc["name"],
                "new_side": side,
                "new_sl": sc.get("sl"),
                "new_tp": sc.get("tp"),
                "skip": skip,
                "would_win": outcome,
                "session": loser.get("session"),
                "killzone": loser.get("killzone"),
            }
        )
    return results


def main():
    ap = argparse.ArgumentParser(description="Loser surgery scenario tester with session.")
    ap.add_argument("--trade-log", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--output", default="logs/loser_scenarios.csv")
    args = ap.parse_args()

    trades = pd.read_parquet(args.trade_log)
    feats = pd.read_parquet(args.features)
    feats["time"] = pd.to_datetime(feats["time"])
    feats = feats.sort_values("time").reset_index(drop=True)
    trades["entry_timestamp"] = pd.to_datetime(trades["entry_timestamp"])
    losers = trades[trades["outcome"] == -1].copy()
    print(f"Loaded {len(trades)} trades; {len(losers)} losers to analyze.")

    all_results = []
    for _, row in losers.iterrows():
        all_results.extend(test_scenarios(row, feats))

    out_df = pd.DataFrame(all_results)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"Saved {len(out_df)} scenario rows to {args.output}")
    if not out_df.empty:
        flips = out_df[out_df["would_win"] == True]
        print(f"Winners via scenarios: {len(flips)} ({len(flips)/len(out_df):.2%})")


if __name__ == "__main__":
    main()
