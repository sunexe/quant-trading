"""
数据获取模块 — 支持 Tushare / AKShare / CSV 三种数据源
"""
import os
import pandas as pd
from pathlib import Path
from loguru import logger
from config.settings import data_source, STORAGE_DIR

for _proxy_key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_proxy_key, None)
os.environ["NO_PROXY"] = "*"


class DataFetcher:
    """统一数据获取接口"""

    def __init__(self, source: str = "tushare"):
        self.source = source
        self._tushare_api = None
        if source == "tushare":
            self._init_tushare()

    def _init_tushare(self):
        try:
            import tushare as ts
            if not data_source.tushare_token:
                logger.warning("TUSHARE_TOKEN 未设置, 请在 .env 中配置")
                return
            ts.set_token(data_source.tushare_token)
            self._tushare_api = ts.pro_api()
            logger.info("Tushare Pro API 初始化成功")
        except ImportError:
            logger.error("请安装 tushare: pip install tushare")

    # ─── 日线数据 ──────────────────────────────────────────

    def fetch_daily(
        self,
        symbol: str,
        start_date: str = "20200101",
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取个股日线行情 (前复权)

        Args:
            symbol: 股票代码, 如 "000001.SZ"
            start_date: 起始日期 "YYYYMMDD"
            end_date: 结束日期, None 表示最新
        """
        if self.source == "tushare" and self._tushare_api:
            return self._fetch_daily_tushare(symbol, start_date, end_date)
        elif self.source == "akshare":
            return self._fetch_daily_akshare(symbol, start_date, end_date)
        else:
            raise ValueError(f"不支持的数据源: {self.source}")

    def fetch_index_daily(
        self,
        symbol: str = "000300.SH",
        start_date: str = "20200101",
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取指数日线行情"""
        if self.source == "tushare" and self._tushare_api:
            df = self._tushare_api.index_daily(
                ts_code=symbol,
                start_date=start_date,
                end_date=end_date,
            )
        elif self.source == "akshare":
            return self._fetch_index_akshare(symbol, start_date, end_date)
        else:
            raise ValueError(f"不支持的数据源: {self.source}")

        return self._normalize_columns(df)

    def fetch_index_components(self, symbol: str = "000300.SH") -> list[str]:
        """获取指数成分股列表"""
        if self.source == "tushare" and self._tushare_api:
            df = self._tushare_api.index_weight(
                index_code=symbol,
                start_date="20240101",
            )
            return df["con_code"].unique().tolist()
        return []

    # ─── Tushare 实现 ─────────────────────────────────────

    def _fetch_daily_tushare(
        self, symbol: str, start_date: str, end_date: str | None
    ) -> pd.DataFrame:
        df = self._tushare_api.daily(
            ts_code=symbol, start_date=start_date, end_date=end_date
        )
        if df.empty:
            return df

        adj = self._tushare_api.adj_factor(
            ts_code=symbol, start_date=start_date, end_date=end_date
        )
        if not adj.empty:
            df = df.merge(adj[["trade_date", "adj_factor"]], on="trade_date")
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col] * df["adj_factor"] / df["adj_factor"].iloc[-1]
            df = df.drop(columns=["adj_factor"])

        return self._normalize_columns(df)

    # ─── AKShare 实现 ─────────────────────────────────────

    def _fetch_daily_akshare(
        self, symbol: str, start_date: str, end_date: str | None
    ) -> pd.DataFrame:
        import akshare as ak

        ak_symbol = symbol.replace(".SZ", "").replace(".SH", "")
        df = ak.stock_zh_a_hist(
            symbol=ak_symbol,
            period="daily",
            start_date=start_date,
            end_date=end_date or "",
            adjust="qfq",
        )
        return self._normalize_columns_ak(df)

    def _fetch_index_akshare(
        self, symbol: str, start_date: str, end_date: str | None
    ) -> pd.DataFrame:
        import akshare as ak

        index_map = {
            "000300.SH": "000300",
            "000016.SH": "000016",
            "000905.SH": "000905",
        }
        ak_symbol = index_map.get(symbol, symbol[:6])
        df = ak.index_zh_a_hist(
            symbol=ak_symbol,
            period="daily",
            start_date=start_date,
            end_date=end_date or "",
        )
        return self._normalize_columns_ak(df)

    # ─── CSV 本地数据 ─────────────────────────────────────

    @staticmethod
    def load_csv(filepath: str | Path) -> pd.DataFrame:
        """从 CSV 加载数据, 要求列: date, open, high, low, close, volume"""
        df = pd.read_csv(filepath, parse_dates=["date"])
        df = df.sort_values("date").reset_index(drop=True)
        return df

    @staticmethod
    def save_csv(df: pd.DataFrame, filepath: str | Path):
        df.to_csv(filepath, index=False)
        logger.info(f"数据已保存到 {filepath}")

    # ─── 工具方法 ─────────────────────────────────────────

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        """统一 Tushare 列名为标准格式"""
        rename_map = {
            "trade_date": "date",
            "vol": "volume",
            "pct_chg": "pct_change",
        }
        df = df.rename(columns=rename_map)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)
        return df

    @staticmethod
    def _normalize_columns_ak(df: pd.DataFrame) -> pd.DataFrame:
        """统一 AKShare 列名为标准格式"""
        rename_map = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "涨跌幅": "pct_change",
        }
        df = df.rename(columns=rename_map)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)
        return df
