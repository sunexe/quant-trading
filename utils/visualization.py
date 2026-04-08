"""
可视化工具 — K线图 / 净值曲线 / 回撤图 / 信号标注
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.figure import Figure


def plot_equity_curve(
    equity: pd.Series,
    benchmark: pd.Series | None = None,
    title: str = "净值曲线",
    figsize: tuple = (14, 6),
) -> Figure:
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(equity.index, equity.values, label="策略净值", linewidth=1.5)

    if benchmark is not None:
        normalized = benchmark / benchmark.iloc[0] * equity.iloc[0]
        ax.plot(normalized.index, normalized.values, label="基准", alpha=0.7, linewidth=1)

    ax.set_title(title)
    ax.set_ylabel("净值")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    return fig


def plot_drawdown(equity: pd.Series, figsize: tuple = (14, 4)) -> Figure:
    fig, ax = plt.subplots(figsize=figsize)
    peak = equity.cummax()
    drawdown = (equity - peak) / peak * 100
    ax.fill_between(drawdown.index, drawdown.values, 0, color="red", alpha=0.3)
    ax.plot(drawdown.index, drawdown.values, color="red", linewidth=0.8)
    ax.set_title("回撤 (%)")
    ax.set_ylabel("回撤 %")
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    return fig


def plot_signals(
    df: pd.DataFrame,
    buy_dates: list,
    sell_dates: list,
    title: str = "交易信号",
    figsize: tuple = (14, 8),
) -> Figure:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, height_ratios=[3, 1], sharex=True)

    ax1.plot(df["date"], df["close"], label="收盘价", linewidth=1)

    buy_df = df[df["date"].isin(buy_dates)]
    sell_df = df[df["date"].isin(sell_dates)]
    ax1.scatter(buy_df["date"], buy_df["close"], marker="^", color="red", s=100, label="买入", zorder=5)
    ax1.scatter(sell_df["date"], sell_df["close"], marker="v", color="green", s=100, label="卖出", zorder=5)

    ax1.set_title(title)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.bar(df["date"], df["volume"], alpha=0.5, color="steelblue")
    ax2.set_ylabel("成交量")
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    return fig


def plot_monthly_returns(returns: pd.Series, figsize: tuple = (12, 6)) -> Figure:
    monthly = returns.resample("M").sum() * 100

    fig, ax = plt.subplots(figsize=figsize)
    colors = ["green" if v >= 0 else "red" for v in monthly.values]
    ax.bar(monthly.index, monthly.values, color=colors, alpha=0.7, width=20)
    ax.set_title("月度收益 (%)")
    ax.set_ylabel("收益 %")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    return fig


def generate_backtest_report(
    equity: pd.Series,
    returns: pd.Series,
    benchmark: pd.Series | None = None,
    save_path: str | None = None,
) -> Figure:
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))

    axes[0].plot(equity.index, equity.values, label="策略净值", linewidth=1.5)
    if benchmark is not None:
        normalized = benchmark / benchmark.iloc[0] * equity.iloc[0]
        axes[0].plot(normalized.index, normalized.values, label="基准", alpha=0.7)
    axes[0].set_title("净值曲线")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    peak = equity.cummax()
    drawdown = (equity - peak) / peak * 100
    axes[1].fill_between(drawdown.index, drawdown.values, 0, color="red", alpha=0.3)
    axes[1].set_title("回撤 (%)")
    axes[1].grid(True, alpha=0.3)

    monthly = returns.resample("M").sum() * 100
    colors = ["green" if v >= 0 else "red" for v in monthly.values]
    axes[2].bar(monthly.index, monthly.values, color=colors, alpha=0.7, width=20)
    axes[2].set_title("月度收益 (%)")
    axes[2].axhline(y=0, color="black", linewidth=0.5)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
