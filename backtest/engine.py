"""
向量化回测引擎 — 信号驱动, 支持止损/止盈/滑点/手续费
"""
import pandas as pd
import numpy as np
from loguru import logger
from strategies.base import Signal, SignalType
from backtest.models import Trade
from backtest.performance import PerformanceAnalyzer
from backtest.risk import RiskManager
from config.settings import backtest as bt_config


class BacktestEngine:
    def __init__(
        self,
        initial_cash: float | None = None,
        commission: float | None = None,
        slippage: float | None = None,
        stamp_tax: float | None = None,
        risk_manager: RiskManager | None = None,
    ):
        self.initial_cash = initial_cash or bt_config.initial_cash
        self.commission = commission or bt_config.commission
        self.slippage = slippage or bt_config.slippage
        self.stamp_tax = stamp_tax or bt_config.stamp_tax
        self.risk_manager = risk_manager or RiskManager()

    def run(
        self,
        df: pd.DataFrame,
        signals: list[Signal],
    ) -> dict:
        """执行回测, 返回交易记录和净值曲线"""
        if df.empty or not signals:
            logger.warning("数据或信号为空")
            return self._empty_result()

        df = df.set_index("date").sort_index()
        cash = self.initial_cash
        position = 0
        entry_price = 0.0
        trades: list[Trade] = []
        current_trade: Trade | None = None

        equity_curve = []
        trade_idx = 0
        signals = sorted(signals, key=lambda s: s.date)

        for date, row in df.iterrows():
            price = row["close"]
            high = row["high"]
            low = row["low"]

            if current_trade and current_trade.stop_loss:
                if current_trade.direction == 1 and low <= current_trade.stop_loss:
                    exit_price = current_trade.stop_loss * (1 - self.slippage)
                    self._close_trade(current_trade, date, exit_price, "stop_loss")
                    cash = self._apply_pnl(cash, current_trade)
                    trades.append(current_trade)
                    current_trade = None
                    position = 0
                    equity_curve.append({"date": date, "cash": cash, "position_value": 0, "equity": cash})
                    continue
                elif current_trade.direction == -1 and high >= current_trade.stop_loss:
                    exit_price = current_trade.stop_loss * (1 + self.slippage)
                    self._close_trade(current_trade, date, exit_price, "stop_loss")
                    cash = self._apply_pnl(cash, current_trade)
                    trades.append(current_trade)
                    current_trade = None
                    position = 0
                    equity_curve.append({"date": date, "cash": cash, "position_value": 0, "equity": cash})
                    continue

            if current_trade and current_trade.take_profit:
                if current_trade.direction == 1 and high >= current_trade.take_profit:
                    exit_price = current_trade.take_profit * (1 - self.slippage)
                    self._close_trade(current_trade, date, exit_price, "take_profit")
                    cash = self._apply_pnl(cash, current_trade)
                    trades.append(current_trade)
                    current_trade = None
                    position = 0
                elif current_trade.direction == -1 and low <= current_trade.take_profit:
                    exit_price = current_trade.take_profit * (1 + self.slippage)
                    self._close_trade(current_trade, date, exit_price, "take_profit")
                    cash = self._apply_pnl(cash, current_trade)
                    trades.append(current_trade)
                    current_trade = None
                    position = 0

            while trade_idx < len(signals) and signals[trade_idx].date <= date:
                sig = signals[trade_idx]
                trade_idx += 1

                if sig.signal_type == SignalType.BUY and position <= 0:
                    if current_trade and position != 0:
                        exit_price = price * (1 - self.slippage)
                        self._close_trade(current_trade, date, exit_price, "signal_reverse")
                        cash = self._apply_pnl(cash, current_trade)
                        trades.append(current_trade)

                    exec_price = price * (1 + self.slippage)
                    position = 1
                    current_trade = Trade(
                        entry_date=date,
                        entry_price=exec_price,
                        direction=1,
                        stop_loss=sig.stop_loss,
                        take_profit=sig.take_profit,
                    )
                    cash -= exec_price * self.commission

                elif sig.signal_type == SignalType.SELL and position >= 0:
                    if current_trade and position != 0:
                        exit_price = price * (1 - self.slippage)
                        self._close_trade(current_trade, date, exit_price, "signal")
                        cash = self._apply_pnl(cash, current_trade)
                        trades.append(current_trade)
                        current_trade = None
                        position = 0

            position_value = position * price if current_trade else 0
            equity = cash + position_value
            equity_curve.append({"date": date, "cash": cash, "position_value": position_value, "equity": equity})

        if current_trade and position != 0:
            last_price = df["close"].iloc[-1]
            self._close_trade(current_trade, df.index[-1], last_price, "end_of_data")
            cash = self._apply_pnl(cash, current_trade)
            trades.append(current_trade)

        equity_df = pd.DataFrame(equity_curve).set_index("date")

        analyzer = PerformanceAnalyzer(equity_df, trades)
        metrics = analyzer.compute_all()

        return {
            "equity_curve": equity_df,
            "trades": trades,
            "metrics": metrics,
        }

    def _close_trade(self, trade: Trade, date, price: float, reason: str):
        trade.exit_date = date
        trade.exit_price = price
        trade.exit_reason = reason
        if trade.direction == 1:
            trade.pnl_pct = (price - trade.entry_price) / trade.entry_price
        else:
            trade.pnl_pct = (trade.entry_price - price) / trade.entry_price
        trade.pnl = trade.pnl_pct * self.initial_cash * 0.1

    def _apply_pnl(self, cash: float, trade: Trade) -> float:
        realized = trade.pnl or 0
        costs = trade.exit_price * self.commission
        if trade.direction == 1:
            costs += trade.exit_price * self.stamp_tax
        return cash + realized - costs

    def _empty_result(self) -> dict:
        return {
            "equity_curve": pd.DataFrame(),
            "trades": [],
            "metrics": {},
        }
