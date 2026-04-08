"""
风控模块 — VaR / CVaR / 仓位管理 / 凯利公式 / 熔断机制
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass
from config.settings import risk as risk_config


@dataclass
class PositionLimit:
    symbol: str
    current_weight: float
    max_weight: float
    current_pnl_pct: float


class RiskManager:
    def __init__(self):
        self.max_position_pct = risk_config.max_position_pct
        self.max_drawdown_pct = risk_config.max_drawdown_pct
        self.max_daily_loss_pct = risk_config.max_daily_loss_pct
        self.var_confidence = risk_config.var_confidence
        self._circuit_breaker_triggered = False
        self._peak_equity = 0.0

    def check_drawdown_breaker(self, current_equity: float) -> bool:
        if current_equity > self._peak_equity:
            self._peak_equity = current_equity

        drawdown = (current_equity - self._peak_equity) / self._peak_equity
        if drawdown < -self.max_drawdown_pct:
            self._circuit_breaker_triggered = True
            return True
        return False

    def reset_breaker(self):
        self._circuit_breaker_triggered = False

    @property
    def is_breaker_triggered(self) -> bool:
        return self._circuit_breaker_triggered

    def check_daily_loss(self, day_start_equity: float, current_equity: float) -> bool:
        daily_loss = (current_equity - day_start_equity) / day_start_equity
        return daily_loss < -self.max_daily_loss_pct

    def position_size_fixed_fraction(self, capital: float, risk_per_trade: float, entry_price: float, stop_price: float) -> int:
        """固定比例仓位计算: 根据止损距离决定仓位"""
        risk_amount = capital * risk_per_trade
        price_risk = abs(entry_price - stop_price)
        if price_risk == 0:
            return 0
        return int(risk_amount / price_risk)

    def position_size_kelly(self, win_rate: float, avg_win: float, avg_loss: float, fraction: float = 0.5) -> float:
        """凯利公式 (fractional Kelly): 返回建议仓位比例"""
        if avg_loss == 0 or win_rate == 0:
            return 0.0
        kelly = win_rate / avg_loss - (1 - win_rate) / avg_win
        kelly = max(0, kelly)
        return kelly * fraction

    @staticmethod
    def var_historical(returns: pd.Series, confidence: float = 0.95) -> float:
        """历史模拟法 VaR"""
        return returns.quantile(1 - confidence)

    @staticmethod
    def var_parametric(returns: pd.Series, confidence: float = 0.95) -> float:
        """参数法 VaR (假设正态分布)"""
        from scipy import stats
        z = stats.norm.ppf(1 - confidence)
        return returns.mean() + z * returns.std()

    @staticmethod
    def cvar(returns: pd.Series, confidence: float = 0.95) -> float:
        """CVaR (Conditional VaR / Expected Shortfall)"""
        var = returns.quantile(1 - confidence)
        return returns[returns <= var].mean()

    @staticmethod
    def monte_carlo_var(
        returns: pd.Series,
        confidence: float = 0.95,
        simulations: int = 10000,
        horizon: int = 1,
    ) -> float:
        """蒙特卡洛 VaR"""
        mu = returns.mean()
        sigma = returns.std()
        simulated = np.random.normal(mu, sigma, (simulations, horizon))
        simulated_returns = simulated.sum(axis=1)
        return np.percentile(simulated_returns, (1 - confidence) * 100)
