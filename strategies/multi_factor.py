"""
多因子选股策略 — 因子计算 / IC 分析 / 打分组合
"""
import pandas as pd
import numpy as np
from strategies.base import BaseStrategy, Signal, SignalType


class MultiFactorStrategy(BaseStrategy):
    """多因子选股: 每月调仓, 按综合因子得分选股"""

    name = "MultiFactor"

    def __init__(
        self,
        top_n: int = 30,
        rebalance_freq: str = "M",
        factor_weights: dict | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.top_n = top_n
        self.rebalance_freq = rebalance_freq
        self.factor_weights = factor_weights or {
            "momentum_20": 0.25,
            "volatility": -0.20,
            "volume_ratio": 0.15,
            "rsi_score": -0.15,
            "ma_score": 0.25,
        }

    def compute_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算单只股票的因子值"""
        df = df.copy()
        df["pct_change"] = df["close"].pct_change()
        df["momentum_20"] = df["close"].pct_change(20)
        df["volatility"] = df["pct_change"].rolling(20).std()
        df["volume_ma_20"] = df["volume"].rolling(20).mean()
        df["volume_ratio"] = df["volume"] / df["volume_ma_20"]

        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        df["rsi_score"] = 100 - (100 / (1 + rs))

        df["ma_score"] = (df["close"] / df["close"].rolling(60).mean() - 1)

        return df

    @staticmethod
    def cross_section_rank(factor_df: pd.DataFrame, factor_name: str) -> pd.Series:
        """截面排名: 在同一日期内对所有股票排名"""
        return factor_df.groupby("date")[factor_name].rank(pct=True)

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        df = self.compute_factors(df)

        factor_cols = list(self.factor_weights.keys())
        available = [f for f in factor_cols if f in df.columns]

        df["composite_score"] = 0.0
        for factor_name in available:
            weight = self.factor_weights[factor_name]
            ranked = df[factor_name].rank(pct=True)
            df["composite_score"] += weight * ranked

        df["rebalance"] = (
            df["date"].dt.to_period(self.rebalance_freq) !=
            df["date"].dt.to_period(self.rebalance_freq).shift(1)
        )

        signals = []
        for i in range(1, len(df)):
            if not df["rebalance"].iloc[i]:
                continue
            if pd.isna(df["composite_score"].iloc[i]):
                continue

            score = df["composite_score"].iloc[i]
            if score > 0.7:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.BUY,
                    price=df["close"].iloc[i],
                    strength=score,
                    metadata={"composite_score": score},
                ))
            elif score < 0.3:
                signals.append(Signal(
                    date=df["date"].iloc[i],
                    symbol="",
                    signal_type=SignalType.SELL,
                    price=df["close"].iloc[i],
                    strength=1 - score,
                    metadata={"composite_score": score},
                ))

        return signals


def calc_factor_ic(
    factor_values: pd.Series,
    forward_returns: pd.Series,
) -> float:
    """计算因子 IC (Information Coefficient) = 因子值与未来收益的 Rank 相关系数"""
    valid = factor_values.notna() & forward_returns.notna()
    if valid.sum() < 10:
        return 0.0
    return factor_values[valid].corr(forward_returns[valid], method="spearman")


def factor_analysis(
    factor_df: pd.DataFrame,
    return_df: pd.DataFrame,
    factor_name: str,
    forward_period: int = 5,
) -> dict:
    """单因子完整分析: IC 均值 / IC_IR / 分组收益"""
    merged = factor_df[["date", "symbol", factor_name]].copy()
    merged["forward_ret"] = return_df.groupby("symbol")["close"].pct_change(forward_period).shift(-forward_period)

    ic_series = merged.groupby("date").apply(
        lambda g: calc_factor_ic(g[factor_name], g["forward_ret"])
    )

    merged["factor_group"] = merged.groupby("date")[factor_name].transform(
        lambda x: pd.qcut(x.rank(method="first"), 5, labels=False, duplicates="drop")
    )
    group_returns = merged.groupby(["date", "factor_group"])["forward_ret"].mean().unstack()

    return {
        "ic_mean": ic_series.mean(),
        "ic_std": ic_series.std(),
        "ic_ir": ic_series.mean() / ic_series.std() if ic_series.std() > 0 else 0,
        "ic_win_rate": (ic_series > 0).mean(),
        "group_returns": group_returns,
        "long_short": group_returns.iloc[:, -1] - group_returns.iloc[:, 0] if group_returns.shape[1] == 5 else None,
    }
