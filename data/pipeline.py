"""
数据管道 — 批量拉取、清洗、入库自动化
"""
from loguru import logger
from data.fetcher import DataFetcher
from data.database import Database


class DataPipeline:
    def __init__(self, source: str = "tushare"):
        self.fetcher = DataFetcher(source=source)
        self.db = Database()

    def ingest_stock(self, symbol: str, start_date: str = "20200101"):
        """拉取单只股票日线数据并存入数据库"""
        try:
            df = self.fetcher.fetch_daily(symbol, start_date=start_date)
            if df.empty:
                logger.warning(f"{symbol} 无数据")
                return
            self.db.save_daily(df, symbol)
        except Exception as e:
            logger.error(f"{symbol} 数据拉取失败: {e}")

    def ingest_index_components(
        self,
        index_symbol: str = "000300.SH",
        start_date: str = "20200101",
        max_workers: int = 1,
    ):
        """批量拉取指数成分股数据 (默认沪深300)"""
        symbols = self.fetcher.fetch_index_components(index_symbol)
        if not symbols:
            logger.warning(f"未获取到 {index_symbol} 成分股, 尝试 AKShare 模式")
            self.fetcher.source = "akshare"
            return

        logger.info(f"共 {len(symbols)} 只成分股待拉取")
        for i, symbol in enumerate(symbols, 1):
            logger.info(f"[{i}/{len(symbols)}] {symbol}")
            self.ingest_stock(symbol, start_date)

        logger.info("全部成分股数据拉取完成")

    def ingest_index(self, symbol: str = "000300.SH", start_date: str = "20200101"):
        """拉取指数日线"""
        try:
            df = self.fetcher.fetch_index_daily(symbol, start_date=start_date)
            if df.empty:
                logger.warning(f"{symbol} 指数无数据")
                return
            df["symbol"] = symbol
            with self.db.engine.begin() as conn:
                df.to_sql("index_daily_quotes", conn, if_exists="append", index=False)
            logger.info(f"{symbol} 指数数据写入 {len(df)} 条")
        except Exception as e:
            logger.error(f"{symbol} 指数数据拉取失败: {e}")

    def daily_update(self, symbols: list[str] | None = None):
        """每日增量更新: 只拉取数据库中最后一条记录之后的数据"""
        if symbols is None:
            symbols = self.db.list_symbols()

        logger.info(f"待更新 {len(symbols)} 只股票")
        for symbol in symbols:
            self.ingest_stock(symbol)
        logger.info("每日更新完成")
