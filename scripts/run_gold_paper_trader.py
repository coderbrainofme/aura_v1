"""
Run a simple paper-trading simulation for XAUUSD using the RSI-based strategy.

This is a bridge between offline historical data and future online pulls
via TwelveData. It loads local CSV bars, simulates trades, and prints a
quick performance summary. Use TelegramNotifier to broadcast signals if desired.
"""
from __future__ import annotations

import argparse
from typing import List

import pandas as pd

from aura.core.enums import Timeframe, Side
from aura.sim.paper_trader import GoldPaperTrader, RSIStrategyConfig


def load_tab_separated(path: str) -> pd.DataFrame:
    """Manual TSV loader to avoid pandas engine quirks."""
    rows: List[dict] = []
    with open(path, "r") as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) != 6:
                continue
            rows.append(
                {
                    "time": parts[0],
                    "open": float(parts[1]),
                    "high": float(parts[2]),
                    "low": float(parts[3]),
                    "close": float(parts[4]),
                    "volume": float(parts[5]),
                }
            )
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
    df = df.dropna(subset=["time"])
    return df


def summarize(trades) -> None:
    wins = [t for t in trades if t.pnl is not None and t.pnl > 0]
    losses = [t for t in trades if t.pnl is not None and t.pnl < 0]
    win_rate = (len(wins) / len(trades) * 100) if trades else 0.0
    total_pnl = sum(float(t.pnl) for t in trades if t.pnl is not None)
    print(f"Trades: {len(trades)} | Wins: {len(wins)} | Losses: {len(losses)}")
    print(f"Win rate: {win_rate:.2f}% | Total pnl (quote units): {total_pnl:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="data/raw/XAUUSD/1h.csv", help="Path to TSV-like OHLCV file")
    parser.add_argument("--timeframe", default="1h", help="Timeframe, e.g., 1h, 15m")
    parser.add_argument("--rsi-oversold", type=float, default=30.0)
    parser.add_argument("--rsi-overbought", type=float, default=70, help="RSI overbought threshold for shorts.")
    parser.add_argument("--hold-bars", type=int, default=10)
    args = parser.parse_args()

    df = load_tab_separated(args.path)
    trader = GoldPaperTrader(RSIStrategyConfig(rsi_oversold=args.rsi_oversold, rsi_overbought=args.rsi_overbought, hold_bars=args.hold_bars))
    tf = Timeframe(args.timeframe)
    trades = trader.run(df, tf)
    summarize(trades)

    # Example: send last trade via Telegram (optional)
    # from aura.engines.telegram_notifier import TelegramNotifier
    # notifier = TelegramNotifier()
    # if trades:
    #     last = trades[-1]
    #     notifier.send_message(f"Aura paper trade {last.side.value} at {last.entry_price} | pnl {last.pnl}")


if __name__ == "__main__":
    main()
