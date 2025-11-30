"""Lightweight paper-trading simulator for gold strategies."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import List, Optional
from uuid import uuid4

import pandas as pd

from aura.core.enums import OrderStatus, Side, Timeframe
from aura.core.types import TradeRecord, Candle
from aura.engines.programmatic_decoders import ProgrammaticDecodersEngine


@dataclass
class RSIStrategyConfig:
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    hold_bars: int = 10


class GoldPaperTrader:
    """Simple paper trader that uses RSI gates + fixed hold duration."""

    def __init__(self, strategy: Optional[RSIStrategyConfig] = None) -> None:
        self.strategy = strategy or RSIStrategyConfig()
        self.decoders = ProgrammaticDecodersEngine()

    def run(self, df: pd.DataFrame, timeframe: Timeframe) -> List[TradeRecord]:
        """Simulate trades over a dataframe of candles."""
        candles: List[Candle] = []
        for _, row in df.iterrows():
            candles.append(
                Candle(
                    symbol="XAUUSD",
                    timeframe=timeframe,
                    time=row["time"],
                    open=Decimal(str(row["open"])),
                    high=Decimal(str(row["high"])),
                    low=Decimal(str(row["low"])),
                    close=Decimal(str(row["close"])),
                    volume=row["volume"],
                )
            )

        trades: List[TradeRecord] = []
        open_trade: Optional[TradeRecord] = None
        open_index = 0

        for idx in range(1, len(candles)):
            window_start = max(0, idx - self.decoders.rsi_period - 5)
            window = candles[window_start:idx]
            features = self.decoders.generate_features(window)
            rsi = features.get("pa.rsi")
            candle = candles[idx]

            # Exit condition: fixed hold bars
            if open_trade and (idx - open_index) >= self.strategy.hold_bars:
                exit_price = candle.close
                pnl = (
                    (exit_price - open_trade.entry_price)
                    if open_trade.side == Side.LONG
                    else (open_trade.entry_price - exit_price)
                )
                closed = open_trade.model_copy(
                    update={
                        "exit_price": exit_price,
                        "exit_time": candle.time,
                        "status": OrderStatus.CLOSED,
                        "pnl": pnl,
                    }
                )
                trades.append(closed)
                open_trade = None

            if open_trade is None and rsi is not None:
                side: Optional[Side] = None
                if rsi < self.strategy.rsi_oversold:
                    side = Side.LONG
                elif rsi > self.strategy.rsi_overbought:
                    side = Side.SHORT

                if side:
                    open_trade = TradeRecord(
                        id=uuid4(),
                        signal_id=uuid4(),
                        symbol=candle.symbol,
                        side=side,
                        status=OrderStatus.OPEN,
                        size=1.0,
                        entry_price=candle.close,
                        exit_price=None,
                        pnl=None,
                        bar_time=candle.time,
                        entry_time=candle.time,
                        exit_time=None,
                        timeframe=candle.timeframe,
                        source="PAPER_TRADER_RSI",
                    )
                    open_index = idx

        return trades


__all__ = ["GoldPaperTrader", "RSIStrategyConfig"]
