"""
量化交易项目配置
支持从环境变量或 .env 文件加载敏感配置
"""
import os
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

# ─── 路径 ───────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
STORAGE_DIR.mkdir(exist_ok=True)


# ─── 数据源配置 ─────────────────────────────────────────
@dataclass
class DataSourceConfig:
    """数据源配置 - Tushare Pro"""
    tushare_token: str = os.getenv("TUSHARE_TOKEN", "")
    # 默认拉取的股票池
    index_symbol: str = "000300.SH"  # 沪深300
    # 数据存储
    db_url: str = os.getenv("DB_URL", f"sqlite:///{STORAGE_DIR / 'quant.db'}")
    csv_dir: Path = STORAGE_DIR / "csv"


# ─── 回测配置 ───────────────────────────────────────────
@dataclass
class BacktestConfig:
    """回测引擎默认参数"""
    initial_cash: float = 1_000_000.0
    commission: float = 0.0003       # 佣金费率 (万三)
    slippage: float = 0.001          # 滑点 (千一)
    stamp_tax: float = 0.001         # 印花税 (千一, 卖出)
    benchmark: str = "000300.SH"
    risk_free_rate: float = 0.03     # 无风险利率 (年化)


# ─── 策略配置 ───────────────────────────────────────────
@dataclass
class StrategyConfig:
    """策略通用参数"""
    # 双均线
    ma_short: int = 5
    ma_long: int = 20
    # 布林带
    boll_period: int = 20
    boll_std: float = 2.0
    # RSI
    rsi_period: int = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    # ATR
    atr_period: int = 14
    # 止损
    stop_loss_pct: float = 0.05      # 5% 止损
    take_profit_pct: float = 0.15    # 15% 止盈


# ─── 风控配置 ───────────────────────────────────────────
@dataclass
class RiskConfig:
    """风险管理参数"""
    max_position_pct: float = 0.3    # 单标的最大仓位 30%
    max_drawdown_pct: float = 0.15   # 组合最大回撤熔断线 15%
    max_daily_loss_pct: float = 0.03 # 单日最大亏损 3%
    var_confidence: float = 0.95     # VaR 置信度


# ─── 全局实例 ───────────────────────────────────────────
data_source = DataSourceConfig()
backtest = BacktestConfig()
strategy = StrategyConfig()
risk = RiskConfig()
