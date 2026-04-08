"""
量化交易系统主入口 — 数据拉取 / 策略回测 / 绩效报告 一键运行
"""
import os
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
from loguru import logger

for _pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import backtest as bt_config
from data.fetcher import DataFetcher
from data.database import Database
from data.pipeline import DataPipeline
from strategies.trend_following import DualMAStrategy, TurtleStrategy
from strategies.mean_reversion import BollingerBandStrategy, RSIStrategy
from strategies.multi_factor import MultiFactorStrategy
from backtest.engine import BacktestEngine
from backtest.performance import PerformanceAnalyzer
from utils.visualization import generate_backtest_report


STOCKS = {
    "600519.SH": "贵州茅台",
    "000858.SZ": "五粮液",
    "601318.SH": "中国平安",
    "000001.SZ": "平安银行",
    "600036.SH": "招商银行",
}


def generate_realistic_data(days: int = 1000) -> pd.DataFrame:
    """基于 A 股统计特征生成更真实的模拟行情"""
    np.random.seed(2024)
    dates = pd.bdate_range(end=datetime.now(), periods=days)

    annual_return = 0.08
    annual_vol = 0.25
    daily_mu = annual_return / 252
    daily_sigma = annual_vol / np.sqrt(252)

    close = 50.0
    records = []

    for i in range(days):
        vol_of_vol = np.random.uniform(0.5, 2.0)
        ret = np.random.normal(daily_mu, daily_sigma * vol_of_vol)
        if np.random.random() < 0.02:
            ret *= np.random.choice([-3, 3])

        prev_close = close
        close = close * (1 + ret)
        close = max(close, 1.0)

        gap = np.random.normal(0, daily_sigma * 0.3)
        open_price = prev_close * (1 + gap)
        intra_range = abs(close - open_price) * np.random.uniform(1.2, 2.5)
        high = max(open_price, close) + intra_range * np.random.uniform(0, 0.5)
        low = min(open_price, close) - intra_range * np.random.uniform(0, 0.5)
        low = max(low, close * 0.9)

        base_vol = 5_000_000
        vol_noise = np.random.lognormal(0, 0.4)
        abs_ret = abs(ret)
        volume = int(base_vol * vol_noise * (1 + abs_ret * 20))

        records.append({
            "date": dates[i],
            "open": round(open_price, 2),
            "high": round(high, 2),
            "low": round(low, 2),
            "close": round(close, 2),
            "volume": volume,
        })

    return pd.DataFrame(records)


def try_fetch_real_data(symbol: str, start_date: str = "20210101") -> pd.DataFrame | None:
    """尝试从 AKShare 拉取真实数据, 失败则返回 None"""
    try:
        fetcher = DataFetcher(source="akshare")
        df = fetcher.fetch_daily(symbol, start_date=start_date)
        if not df.empty:
            return df
    except Exception as e:
        logger.warning(f"AKShare 拉取 {symbol} 失败: {e}")
    return None


def run_single_stock(symbol: str, name: str, df: pd.DataFrame):
    engine = BacktestEngine()
    strategies = {
        "双均线(5/20)": DualMAStrategy(short_period=5, long_period=20),
        "布林带(20,2)": BollingerBandStrategy(period=20, num_std=2.0),
        "RSI(14)": RSIStrategy(period=14),
        "海龟交易": TurtleStrategy(entry_period=20, exit_period=10),
    }

    for strategy_name, strategy in strategies.items():
        signals = strategy.run(df)
        result = engine.run(df, signals)

        if result["metrics"]:
            logger.info(f"  {strategy_name}: 信号{len(signals)}个 | "
                        f"年化{result['metrics']['annual_return']:.1%} | "
                        f"夏普{result['metrics']['sharpe_ratio']:.2f} | "
                        f"回撤{result['metrics']['max_drawdown']:.1%} | "
                        f"胜率{result['metrics']['win_rate']:.0%} | "
                        f"交易{result['metrics']['total_trades']}次")
        else:
            logger.info(f"  {strategy_name}: 无交易记录")


def run_backtest():
    logger.info("=== 量化交易系统 回测 ===\n")

    use_real = False
    real_df = try_fetch_real_data("600519.SH", "20210101")
    if real_df is not None and len(real_df) > 100:
        use_real = True
        logger.info(f"✓ AKShare 数据源可用, 使用真实行情\n")
    else:
        logger.info(f"✗ 外部数据源不可用, 使用高仿真模拟数据 (A股市特征)\n")

    if use_real:
        logger.info(f"{'='*60}")
        for symbol, name in STOCKS.items():
            df = try_fetch_real_data(symbol, "20210101")
            if df is None or len(df) < 100:
                logger.warning(f"{name}({symbol}) 数据不足, 跳过")
                continue

            logger.info(f"{name}({symbol}): {len(df)}个交易日 "
                        f"{df['date'].min().date()} ~ {df['date'].max().date()}")
            run_single_stock(symbol, name, df)
            logger.info("")
    else:
        df = generate_realistic_data(1000)
        symbol = "SIMULATE"
        name = "模拟标的(A股特征)"

        logger.info(f"{name}: {len(df)}个交易日 "
                    f"{df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}")
        logger.info(f"价格区间: {df['close'].min():.2f} ~ {df['close'].max():.2f}")
        logger.info("")

        run_single_stock(symbol, name, df)

    logger.info(f"\n{'='*60}")
    logger.info("=== 回测完成 ===")
    if not use_real:
        logger.info("提示: 网络恢复后自动使用 AKShare 真实数据, 或配置 TUSHARE_TOKEN:")
        logger.info("  1. cp .env.example .env")
        logger.info("  2. 编辑 .env 填入 TUSHARE_TOKEN")
        logger.info("  3. python main.py")


if __name__ == "__main__":
    run_backtest()
