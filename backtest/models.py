"""
回测数据模型 — Trade / Position 等共享数据类
"""
from dataclasses import dataclass
import pandas as pd


@dataclass
class Trade:
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp | None = None
    exit_price: float | None = None
    direction: int = 1
    size: float = 1.0
    stop_loss: float | None = None
    take_profit: float | None = None
    pnl: float | None = None
    pnl_pct: float | None = None
    exit_reason: str = ""
