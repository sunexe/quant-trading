"""
数据存储模块 — SQLite (开发) / PostgreSQL (生产)
自动建表, 增量更新
"""
import pandas as pd
from sqlalchemy import create_engine, text, MetaData, Table, Column, String, Float, DateTime, Integer
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from loguru import logger
from config.settings import data_source


class Database:
    def __init__(self, db_url: str | None = None):
        self.engine = create_engine(db_url or data_source.db_url)
        self.metadata = MetaData()
        self._define_tables()
        self.metadata.create_all(self.engine)

    def _define_tables(self):
        self.daily_table = Table(
            "daily_quotes", self.metadata,
            Column("symbol", String(16), nullable=False),
            Column("date", DateTime, nullable=False),
            Column("open", Float),
            Column("high", Float),
            Column("low", Float),
            Column("close", Float),
            Column("volume", Float),
            Column("amount", Float),
            Column("pct_change", Float),
        )

        self.index_daily_table = Table(
            "index_daily_quotes", self.metadata,
            Column("symbol", String(16), nullable=False),
            Column("date", DateTime, nullable=False),
            Column("open", Float),
            Column("high", Float),
            Column("low", Float),
            Column("close", Float),
            Column("volume", Float),
            Column("amount", Float),
            Column("pct_change", Float),
        )

    def save_daily(self, df: pd.DataFrame, symbol: str):
        df = df.copy()
        df["symbol"] = symbol
        with self.engine.begin() as conn:
            existing = pd.read_sql(
                f"SELECT MAX(date) as max_date FROM daily_quotes WHERE symbol = '{symbol}'",
                conn,
            )
            if not existing.empty and pd.notna(existing["max_date"].iloc[0]):
                last_date = pd.Timestamp(existing["max_date"].iloc[0])
                df = df[df["date"] > last_date]
                if df.empty:
                    logger.info(f"{symbol} 数据已是最新")
                    return

            df.to_sql("daily_quotes", conn, if_exists="append", index=False)
            logger.info(f"{symbol} 写入 {len(df)} 条记录")

    def load_daily(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        query = f"SELECT * FROM daily_quotes WHERE symbol = '{symbol}'"
        if start_date:
            query += f" AND date >= '{start_date}'"
        if end_date:
            query += f" AND date <= '{end_date}'"
        query += " ORDER BY date"

        with self.engine.connect() as conn:
            return pd.read_sql(query, conn)

    def list_symbols(self) -> list[str]:
        with self.engine.connect() as conn:
            result = conn.execute(text("SELECT DISTINCT symbol FROM daily_quotes"))
            return [row[0] for row in result]
