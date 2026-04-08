"""
策略基类 — 所有策略继承此基类, 统一接口
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
import numpy as np


class SignalType(Enum):
    BUY = 1
    SELL = -1
    HOLD = 0


@dataclass
class Signal:
    date: pd.Timestamp
    symbol: str
    signal_type: SignalType
    price: float
    strength: float = 1.0          # 信号强度 0~1
    stop_loss: float | None = None
    take_profit: float | None = None
    metadata: dict = field(default_factory=dict)


class BaseStrategy(ABC):
    """策略基类: 子类只需实现 generate_signals()"""

    name: str = "BaseStrategy"
    params: dict = {}

    def __init__(self, **kwargs):
        self.params = {**self.params, **kwargs}

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        """输入行情数据, 输出交易信号列表"""
        ...

    def validate_data(self, df: pd.DataFrame) -> bool:
        required = {"date", "open", "high", "low", "close", "volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"缺少必要列: {missing}")
        return True

    def run(self, df: pd.DataFrame) -> list[Signal]:
        self.validate_data(df)
        signals = self.generate_signals(df)
        signals.sort(key=lambda s: s.date)
        return signals

    def __repr__(self):
        return f"{self.name}({self.params})"
