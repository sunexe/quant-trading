"""
趋势跟踪策略 — 双均线 / 海龟交易法 / 自适应均线
"""
import pandas as pd
import numpy as np
from strategies.base import BaseStrategy, Signal, SignalType
from utils.indicators import sma, ema, atr


class DualMAStrategy(BaseStrategy):
    """双均线交叉策略: 短均线上穿长均线买入, 下穿卖出"""

    name = "DualMA"

    def __init__(self, short_period: int = 5, long_period: int = 20, **kwargs):
        super().__init__(**kwargs)
        self.short_period = short_period
        self.long_period = long_period

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        df = df.copy()
        df["ma_short"] = sma(df["close"], self.short_period)
        df["ma_long"] = sma(df["close"], self.long_period)

        signals = []
        position = 0

        for i in range(1, len(df)):
            if pd.isna(df["ma_short"].iloc[i]) or pd.isna(df["ma_long"].iloc[i]):
                continue

            prev_short = df["ma_short"].iloc[i - 1]
            prev_long = df["ma_long"].iloc[i - 1]
            curr_short = df["ma_short"].iloc[i]
            curr_long = df["ma_long"].iloc[i]

            if prev_short <= prev_long and curr_short > curr_long and position <= 0:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.BUY,
                    price=df["close"].iloc[i],
                    strength=1.0,
                ))
                position = 1
            elif prev_short >= prev_long and curr_short < curr_long and position >= 0:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.SELL,
                    price=df["close"].iloc[i],
                    strength=1.0,
                ))
                position = -1

        return signals


class TurtleStrategy(BaseStrategy):
    """海龟交易法: 唐奇安通道突破 + ATR 止损 + 金字塔加仓"""

    name = "Turtle"

    def __init__(
        self,
        entry_period: int = 20,
        exit_period: int = 10,
        atr_period: int = 20,
        atr_stop_multiplier: float = 2.0,
        max_units: int = 4,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.entry_period = entry_period
        self.exit_period = exit_period
        self.atr_period = atr_period
        self.atr_stop_multiplier = atr_stop_multiplier
        self.max_units = max_units

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        df = df.copy()
        df["high_channel"] = df["high"].rolling(self.entry_period).max()
        df["low_channel"] = df["low"].rolling(self.entry_period).min()
        df["exit_high"] = df["high"].rolling(self.exit_period).max()
        df["exit_low"] = df["low"].rolling(self.exit_period).min()
        df["atr"] = atr(df["high"], df["low"], df["close"], self.atr_period)

        signals = []
        position = 0
        entry_price = 0.0
        stop_price = 0.0

        for i in range(self.entry_period, len(df)):
            if pd.isna(df["atr"].iloc[i]):
                continue

            close = df["close"].iloc[i]
            high_channel = df["high_channel"].iloc[i - 1]
            low_channel = df["low_channel"].iloc[i - 1]
            exit_low = df["exit_low"].iloc[i - 1]
            exit_high = df["exit_high"].iloc[i - 1]
            curr_atr = df["atr"].iloc[i]

            if close > high_channel and position < self.max_units:
                stop = close - self.atr_stop_multiplier * curr_atr
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.BUY,
                    price=close,
                    strength=1.0 / self.max_units,
                    stop_loss=stop,
                ))
                if position == 0:
                    entry_price = close
                    stop_price = stop
                position += 1

            elif position > 0 and (close < exit_low or close < stop_price):
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.SELL,
                    price=close,
                ))
                position = 0

            elif position > 0:
                new_stop = close - self.atr_stop_multiplier * curr_atr
                stop_price = max(stop_price, new_stop)

        return signals
