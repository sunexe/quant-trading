"""
技术指标计算库 — 纯 Pandas 实现, 不依赖 TA-Lib
"""
import pandas as pd
import numpy as np


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, signal)
    hist = (dif - dea) * 2
    return dif, dea, hist


def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = sma(series, period)
    std = series.rolling(window=period).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return upper, mid, lower


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.rolling(window=period).mean()


def kdj(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    lowest_low = low.rolling(window=n).min()
    highest_high = high.rolling(window=n).max()
    rsv = (close - lowest_low) / (highest_high - lowest_low) * 100
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    atr_val = atr(high, low, close, period)
    plus_di = 100 * ema(plus_dm, period) / atr_val
    minus_di = 100 * ema(minus_dm, period) / atr_val
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di) * 100
    return ema(dx, period)


def hurst_exponent(series: pd.Series, max_lag: int = 20) -> float:
    """Hurst 指数: H>0.5 趋势, H<0.5 均值回归, H≈0.5 随机游走"""
    lags = range(2, max_lag)
    tau = [series.rolling(window=lag).std().dropna().mean() for lag in lags]
    tau = [t for t in tau if t > 0]
    if len(tau) < 2:
        return 0.5
    log_lags = np.log(list(range(2, 2 + len(tau))))
    log_tau = np.log(tau)
    poly = np.polyfit(log_lags, log_tau, 1)
    return poly[0]


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """给 DataFrame 批量添加技术指标列"""
    df = df.copy()

    df["sma_5"] = sma(df["close"], 5)
    df["sma_10"] = sma(df["close"], 10)
    df["sma_20"] = sma(df["close"], 20)
    df["sma_60"] = sma(df["close"], 60)
    df["ema_12"] = ema(df["close"], 12)
    df["ema_26"] = ema(df["close"], 26)

    df["rsi_14"] = rsi(df["close"], 14)

    dif, dea, hist = macd(df["close"])
    df["macd_dif"] = dif
    df["macd_dea"] = dea
    df["macd_hist"] = hist

    upper, mid, lower = bollinger_bands(df["close"])
    df["boll_upper"] = upper
    df["boll_mid"] = mid
    df["boll_lower"] = lower
    df["boll_width"] = (upper - lower) / mid

    df["atr_14"] = atr(df["high"], df["low"], df["close"], 14)

    k, d, j = kdj(df["high"], df["low"], df["close"])
    df["kDJ_k"] = k
    df["kdj_d"] = d
    df["kdj_j"] = j

    df["adx_14"] = adx(df["high"], df["low"], df["close"], 14)

    df["pct_change"] = df["close"].pct_change()
    df["volatility_20"] = df["pct_change"].rolling(20).std() * np.sqrt(252)
    df["volume_ma_5"] = sma(df["volume"], 5)
    df["volume_ma_20"] = sma(df["volume"], 20)
    df["volume_ratio"] = df["volume"] / df["volume_ma_20"]

    return df
