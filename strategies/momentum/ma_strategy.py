"""Moving Average crossover strategy."""

import pandas as pd
import numpy as np


def generate_ma_signals(close, ma_period=10):
    """Generate buy/sell signals based on price crossing MA.

    Args:
        close: pd.Series of closing prices
        ma_period: Moving average period (default 10)

    Returns:
        tuple of (entries, exits) as pd.Series of boolean
        - entries: True when price crosses above MA (buy signal)
        - exits: True when price crosses below MA (sell signal)
    """
    ma = close.rolling(window=ma_period).mean()

    above_ma = close > ma
    below_ma = close <= ma

    entries = (below_ma.shift(1) == True) & (above_ma == True)
    exits = (above_ma.shift(1) == True) & (below_ma == True)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits


def generate_dual_ma_signals(close, fast_period=10, slow_period=30):
    """Generate signals based on fast MA crossing slow MA.

    Args:
        close: pd.Series of closing prices
        fast_period: Fast MA period
        slow_period: Slow MA period

    Returns:
        tuple of (entries, exits)
    """
    fast_ma = close.rolling(window=fast_period).mean()
    slow_ma = close.rolling(window=slow_period).mean()

    fast_above_slow = fast_ma > slow_ma
    fast_below_slow = fast_ma <= slow_ma

    entries = (fast_below_slow.shift(1) == True) & (fast_above_slow == True)
    exits = (fast_above_slow.shift(1) == True) & (fast_below_slow == True)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits


def ma_optimize(close, periods):
    """Run MA strategy across a range of periods and return best by Sharpe.

    Args:
        close: pd.Series of closing prices
        periods: list of MA periods to test

    Returns:
        pd.DataFrame with results per period
    """
    import vectorbt as vbt
    from config import INITIAL_CASH, COMMISSION, SLIPPAGE

    records = []
    for p in periods:
        ma = close.rolling(window=p).mean()
        entries = (close > ma).astype(bool)
        exits = (close <= ma).astype(bool)

        pf = vbt.Portfolio.from_signals(
            close, entries=entries, exits=exits,
            init_cash=INITIAL_CASH, commission=COMMISSION, slippage=SLIPPAGE
        )
        stats = pf.stats()
        records.append({
            "ma_period": p,
            "total_return": stats["Total Return [%]"],
            "sharpe_ratio": stats["Sharpe Ratio"],
            "max_drawdown": stats["Max Drawdown [%]"],
            "total_trades": stats["Total Trades"],
            "win_rate": stats["Win Rate [%]"],
            "final_value": stats["End Value"],
        })

    return pd.DataFrame(records).set_index("ma_period")
