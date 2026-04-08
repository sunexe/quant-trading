"""
绩效分析 — 夏普比率 / 最大回撤 / Calmar / Sortino / 胜率 / 盈亏比
"""
import pandas as pd
import numpy as np
from backtest.models import Trade
from config.settings import backtest as bt_config


class PerformanceAnalyzer:
    def __init__(self, equity_curve: pd.DataFrame, trades: list[Trade]):
        self.equity = equity_curve
        self.trades = trades

    def compute_all(self) -> dict:
        if self.equity.empty:
            return {}

        equity = self.equity["equity"]
        returns = equity.pct_change().dropna()

        metrics = {
            "total_return": self.total_return(equity),
            "annual_return": self.annual_return(equity),
            "max_drawdown": self.max_drawdown(equity),
            "max_drawdown_duration": self.max_drawdown_duration(equity),
            "sharpe_ratio": self.sharpe_ratio(returns),
            "sortino_ratio": self.sortino_ratio(returns),
            "calmar_ratio": self.calmar_ratio(equity, returns),
            "volatility": self.annual_volatility(returns),
            "win_rate": self.win_rate(),
            "profit_loss_ratio": self.profit_loss_ratio(),
            "total_trades": len(self.trades),
            "avg_holding_days": self.avg_holding_days(),
        }

        return metrics

    @staticmethod
    def total_return(equity: pd.Series) -> float:
        return (equity.iloc[-1] / equity.iloc[0]) - 1

    @staticmethod
    def annual_return(equity: pd.Series) -> float:
        total_days = (equity.index[-1] - equity.index[0]).days
        if total_days == 0:
            return 0.0
        total_ret = equity.iloc[-1] / equity.iloc[0]
        return total_ret ** (252 / total_days) - 1

    @staticmethod
    def max_drawdown(equity: pd.Series) -> float:
        peak = equity.cummax()
        drawdown = (equity - peak) / peak
        return drawdown.min()

    @staticmethod
    def max_drawdown_duration(equity: pd.Series) -> int:
        peak = equity.cummax()
        is_drawdown = equity < peak
        groups = (~is_drawdown).cumsum()
        durations = is_drawdown.groupby(groups).sum()
        return int(durations.max()) if len(durations) > 0 else 0

    @staticmethod
    def sharpe_ratio(returns: pd.Series, rf: float | None = None) -> float:
        rf = rf or bt_config.risk_free_rate / 252
        excess = returns - rf
        if excess.std() == 0:
            return 0.0
        return excess.mean() / excess.std() * np.sqrt(252)

    @staticmethod
    def sortino_ratio(returns: pd.Series, rf: float | None = None) -> float:
        rf = rf or bt_config.risk_free_rate / 252
        excess = returns - rf
        downside = excess[excess < 0]
        if downside.std() == 0:
            return 0.0
        return excess.mean() / downside.std() * np.sqrt(252)

    def calmar_ratio(self, equity: pd.Series, returns: pd.Series) -> float:
        mdd = abs(self.max_drawdown(equity))
        if mdd == 0:
            return 0.0
        return self.annual_return(equity) / mdd

    @staticmethod
    def annual_volatility(returns: pd.Series) -> float:
        return returns.std() * np.sqrt(252)

    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        wins = sum(1 for t in self.trades if t.pnl_pct and t.pnl_pct > 0)
        return wins / len(self.trades)

    def profit_loss_ratio(self) -> float:
        profits = [t.pnl_pct for t in self.trades if t.pnl_pct and t.pnl_pct > 0]
        losses = [abs(t.pnl_pct) for t in self.trades if t.pnl_pct and t.pnl_pct <= 0]
        avg_profit = np.mean(profits) if profits else 0
        avg_loss = np.mean(losses) if losses else 1
        return avg_profit / avg_loss if avg_loss > 0 else 0

    def avg_holding_days(self) -> float:
        if not self.trades:
            return 0.0
        days = []
        for t in self.trades:
            if t.entry_date and t.exit_date:
                days.append((t.exit_date - t.entry_date).days)
        return np.mean(days) if days else 0.0

    def print_report(self, metrics: dict | None = None):
        from rich.console import Console
        from rich.table import Table

        metrics = metrics or self.compute_all()
        console = Console()

        table = Table(title="回测绩效报告")
        table.add_column("指标", style="cyan")
        table.add_column("值", style="green")

        formatters = {
            "total_return": lambda v: f"{v:.2%}",
            "annual_return": lambda v: f"{v:.2%}",
            "max_drawdown": lambda v: f"{v:.2%}",
            "max_drawdown_duration": lambda v: f"{v} 天",
            "sharpe_ratio": lambda v: f"{v:.2f}",
            "sortino_ratio": lambda v: f"{v:.2f}",
            "calmar_ratio": lambda v: f"{v:.2f}",
            "volatility": lambda v: f"{v:.2%}",
            "win_rate": lambda v: f"{v:.2%}",
            "profit_loss_ratio": lambda v: f"{v:.2f}",
            "total_trades": lambda v: f"{v}",
            "avg_holding_days": lambda v: f"{v:.1f} 天",
        }

        for key, fmt in formatters.items():
            if key in metrics:
                table.add_row(key, fmt(metrics[key]))

        console.print(table)
