"""
均值回归策略 — 布林带 / RSI / 配对交易
"""
import pandas as pd
import numpy as np
from strategies.base import BaseStrategy, Signal, SignalType
from utils.indicators import bollinger_bands, rsi as calc_rsi


class BollingerBandStrategy(BaseStrategy):
    """布林带均值回归: 价格触及下轨买入, 触及上轨卖出"""

    name = "BollingerBand"

    def __init__(
        self,
        period: int = 20,
        num_std: float = 2.0,
        use_mid_exit: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.period = period
        self.num_std = num_std
        self.use_mid_exit = use_mid_exit

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        df = df.copy()
        upper, mid, lower = bollinger_bands(df["close"], self.period, self.num_std)
        df["boll_upper"] = upper
        df["boll_mid"] = mid
        df["boll_lower"] = lower

        signals = []
        position = 0

        for i in range(self.period, len(df)):
            if pd.isna(upper.iloc[i]):
                continue

            close = df["close"].iloc[i]

            if close <= lower.iloc[i] and position <= 0:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.BUY,
                    price=close,
                    strength=min(1.0, (mid.iloc[i] - close) / (mid.iloc[i] - lower.iloc[i])),
                    stop_loss=close * 0.95,
                ))
                position = 1
            elif close >= upper.iloc[i] and position >= 0:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.SELL,
                    price=close,
                ))
                position = -1
            elif self.use_mid_exit and position == 1 and close >= mid.iloc[i]:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.SELL,
                    price=close,
                ))
                position = 0
            elif self.use_mid_exit and position == -1 and close <= mid.iloc[i]:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.BUY,
                    price=close,
                ))
                position = 0

        return signals


class RSIStrategy(BaseStrategy):
    """RSI 超买超卖策略: RSI < oversold 买入, RSI > overbought 卖出"""

    name = "RSI"

    def __init__(
        self,
        period: int = 14,
        overbought: float = 70.0,
        oversold: float = 30.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.period = period
        self.overbought = overbought
        self.oversold = oversold

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        df = df.copy()
        df["rsi"] = calc_rsi(df["close"], self.period)

        signals = []
        position = 0

        for i in range(self.period + 1, len(df)):
            if pd.isna(df["rsi"].iloc[i]):
                continue

            rsi_val = df["rsi"].iloc[i]
            close = df["close"].iloc[i]

            if rsi_val < self.oversold and position <= 0:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.BUY,
                    price=close,
                    strength=(self.oversold - rsi_val) / self.oversold,
                ))
                position = 1
            elif rsi_val > self.overbought and position >= 0:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.SELL,
                    price=close,
                    strength=(rsi_val - self.overbought) / (100 - self.overbought),
                ))
                position = -1
            elif position == 1 and rsi_val > 50:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.SELL,
                    price=close,
                ))
                position = 0
            elif position == -1 and rsi_val < 50:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.BUY,
                    price=close,
                ))
                position = 0

        return signals


class PairsTradingStrategy(BaseStrategy):
    """配对交易: 基于协整关系的统计套利"""

    name = "PairsTrading"

    def __init__(
        self,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        lookback: int = 60,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.lookback = lookback

    @staticmethod
    def test_cointegration(series_a: pd.Series, series_b: pd.Series) -> tuple[float, float]:
        """Engle-Granger 协整检验, 返回 (p_value, hedge_ratio)"""
        from statsmodels.tsa.stattools import coint
        from statsmodels.regression.linear_model import OLS
        import statsmodels.api as sm

        score, pvalue, _ = coint(series_a, series_b)

        x = sm.add_constant(series_b)
        model = OLS(series_a, x).fit()
        hedge_ratio = model.params.iloc[1]

        return pvalue, hedge_ratio

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        """df 需包含 close_a 和 close_b 两列 (两只股票的价格)"""
        df = df.copy()

        if "close_a" not in df.columns or "close_b" not in df.columns:
            raise ValueError("配对交易需要 close_a 和 close_b 列")

        hedge_ratio = 1.0
        if len(df) > self.lookback * 2:
            _, hedge_ratio = self.test_cointegration(
                df["close_a"].iloc[: self.lookback * 2],
                df["close_b"].iloc[: self.lookback * 2],
            )

        spread = df["close_a"] - hedge_ratio * df["close_b"]
        spread_mean = spread.rolling(self.lookback).mean()
        spread_std = spread.rolling(self.lookback).std()
        z_score = (spread - spread_mean) / spread_std

        signals = []
        position = 0

        for i in range(self.lookback, len(df)):
            if pd.isna(z_score.iloc[i]):
                continue

            z = z_score.iloc[i]

            if z > self.entry_z and position <= 0:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.SELL,
                    price=z,
                    strength=min(1.0, z / 4),
                    metadata={"z_score": z, "action": "short_spread"},
                ))
                position = 1
            elif z < -self.entry_z and position >= 0:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.BUY,
                    price=z,
                    strength=min(1.0, abs(z) / 4),
                    metadata={"z_score": z, "action": "long_spread"},
                ))
                position = -1
            elif position == 1 and z < self.exit_z:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.BUY,
                    price=z,
                    metadata={"z_score": z, "action": "close"},
                ))
                position = 0
            elif position == -1 and z > -self.exit_z:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.SELL,
                    price=z,
                    metadata={"z_score": z, "action": "close"},
                ))
                position = 0

        return signals
