"""测试技术指标计算"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.indicators import sma, ema, rsi, macd, bollinger_bands, atr, add_all_indicators


def _make_price_df(n: int = 100) -> pd.DataFrame:
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 100 + np.cumsum(np.random.normal(0, 1, n))
    high = close + np.random.uniform(0, 2, n)
    low = close - np.random.uniform(0, 2, n)
    return pd.DataFrame({"date": dates, "close": close, "high": high, "low": low, "volume": 1e6})


def test_sma():
    s = pd.Series([1, 2, 3, 4, 5], dtype=float)
    result = sma(s, 3)
    assert np.isnan(result.iloc[0])
    assert np.isnan(result.iloc[1])
    assert result.iloc[2] == 2.0
    assert result.iloc[3] == 3.0
    assert result.iloc[4] == 4.0
    print("✓ SMA 通过")


def test_ema():
    s = pd.Series([1, 2, 3, 4, 5], dtype=float)
    result = ema(s, 3)
    assert len(result) == 5
    assert all(result.notna())
    print("✓ EMA 通过")


def test_rsi_range():
    df = _make_price_df(100)
    result = rsi(df["close"], 14)
    valid = result.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()
    print("✓ RSI 范围 [0, 100] 通过")


def test_macd_output_length():
    df = _make_price_df(100)
    dif, dea, hist = macd(df["close"])
    assert len(dif) == len(df)
    assert len(dea) == len(df)
    assert len(hist) == len(df)
    print("✓ MACD 输出长度通过")


def test_bollinger_bands():
    df = _make_price_df(100)
    upper, mid, lower = bollinger_bands(df["close"], 20)
    valid_idx = upper.dropna().index
    assert (upper[valid_idx] >= mid[valid_idx]).all()
    assert (lower[valid_idx] <= mid[valid_idx]).all()
    print("✓ 布林带 upper >= mid >= lower 通过")


def test_atr_positive():
    df = _make_price_df(100)
    result = atr(df["high"], df["low"], df["close"], 14)
    valid = result.dropna()
    assert (valid >= 0).all()
    print("✓ ATR 非负通过")


def test_add_all_indicators():
    df = _make_price_df(100)
    result = add_all_indicators(df)
    expected_cols = ["sma_5", "sma_20", "rsi_14", "macd_dif", "boll_upper", "atr_14", "adx_14"]
    for col in expected_cols:
        assert col in result.columns, f"缺少列: {col}"
    print("✓ add_all_indicators 输出列通过")


if __name__ == "__main__":
    test_sma()
    test_ema()
    test_rsi_range()
    test_macd_output_length()
    test_bollinger_bands()
    test_atr_positive()
    test_add_all_indicators()
    print("\n全部测试通过 ✓")
