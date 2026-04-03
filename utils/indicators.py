"""Technical indicators utilities."""

import numpy as np
import pandas as pd


def calculate_rsi(close, period=14):
    """Calculate Relative Strength Index.

    Args:
        close: pd.Series of closing prices
        period: RSI period (default 14)

    Returns:
        pd.Series of RSI values
    """
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_macd(close, fast=12, slow=26, signal=9):
    """Calculate MACD indicator.

    Args:
        close: pd.Series of closing prices
        fast: Fast EMA period
        slow: Slow EMA period
        signal: Signal line period

    Returns:
        dict with 'macd', 'signal', 'histogram'
    """
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    return {
        "macd": macd_line,
        "signal": signal_line,
        "histogram": histogram
    }


def calculate_bollinger_bands(close, period=20, std_dev=2):
    """Calculate Bollinger Bands.

    Args:
        close: pd.Series of closing prices
        period: Moving average period
        std_dev: Number of standard deviations

    Returns:
        dict with 'upper', 'middle', 'lower'
    """
    middle = close.rolling(window=period).mean()
    std = close.rolling(window=period).std()

    return {
        "upper": middle + (std * std_dev),
        "middle": middle,
        "lower": middle - (std * std_dev)
    }


def calculate_atr(high, low, close, period=14):
    """Calculate Average True Range.

    Args:
        high: pd.Series of high prices
        low: pd.Series of low prices
        close: pd.Series of closing prices
        period: ATR period

    Returns:
        pd.Series of ATR values
    """
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()

    return atr


def calculate_adx(high, low, close, period=14):
    """Calculate Average Directional Index.

    Args:
        high: pd.Series of high prices
        low: pd.Series of low prices
        close: pd.Series of closing prices
        period: ADX period

    Returns:
        dict with 'adx', 'plus_di', 'minus_di'
    """
    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm < 0] = 0

    tr = calculate_atr(high, low, close, period=1)

    plus_di = 100 * (plus_dm.rolling(window=period).mean() / tr)
    minus_di = 100 * (minus_dm.rolling(window=period).mean() / tr)

    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
    adx = dx.rolling(window=period).mean()

    return {
        "adx": adx,
        "plus_di": plus_di,
        "minus_di": minus_di
    }


def calculate_stochastic(high, low, close, k_period=14, d_period=3):
    """Calculate Stochastic Oscillator.

    Args:
        high: pd.Series of high prices
        low: pd.Series of low prices
        close: pd.Series of closing prices
        k_period: %K period
        d_period: %D period

    Returns:
        dict with 'k', 'd'
    """
    lowest_low = low.rolling(window=k_period).min()
    highest_high = high.rolling(window=k_period).max()

    k = 100 * (close - lowest_low) / (highest_high - lowest_low)
    d = k.rolling(window=d_period).mean()

    return {"k": k, "d": d}
