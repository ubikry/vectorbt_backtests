"""Core + Satellite Strategy for BTC Hodlers.

80% core position (long-term hold)
20% satellite position (swing trading for extra returns)
"""

import pandas as pd
import numpy as np


def generate_core_satellite_signals(close, short_ma=10, long_ma=50, satellite_ratio=0.2):
    """Generate signals for core+satellite strategy.
    
    Args:
        close: Price series
        short_ma: Short MA period for satellite trades
        long_ma: Long MA for trend confirmation
        satellite_ratio: Ratio of capital for satellite trades (0.2 = 20%)
    
    Returns:
        entries, exits, position_size (0-1)
    """
    short = close.rolling(short_ma).mean()
    long = close.rolling(long_ma).mean()
    
    # Trend: short MA above long MA = uptrend
    trend_up = short > long
    
    # Signals for satellite portion
    entries = (short > long) & (short.shift(1) <= long.shift(1))
    exits = (short < long) & (short.shift(1) >= long.shift(1))
    
    # Position size: 0 = all core (hold), 1 = full satellite active
    position_size = np.where(trend_up, satellite_ratio, 0)
    
    return entries, exits, position_size


def generate_ma_signals(close, short_ma=20, long_ma=30, allow_short=False):
    """MA crossover strategy with optional shorting.
    
    Args:
        close: Price series
        short_ma: Short MA period
        long_ma: Long MA period
        allow_short: If True, allow short positions when MA crosses down
    
    Returns:
        entries (long entries), exits (long exits), short_entries, short_exits
    """
    short = close.rolling(short_ma).mean()
    long = close.rolling(long_ma).mean()
    
    # Long signals: short MA crosses above long MA
    entries = (short > long) & (short.shift(1) <= long.shift(1))
    # Long exits: short MA crosses below long MA
    exits = (short < long) & (short.shift(1) >= long.shift(1))
    
    if allow_short:
        # Short signals: short MA crosses below long MA
        short_entries = (short < long) & (short.shift(1) >= long.shift(1))
        # Short exits: short MA crosses above long MA
        short_exits = (short > long) & (short.shift(1) <= long.shift(1))
    else:
        short_entries = pd.Series(False, index=close.index)
        short_exits = pd.Series(False, index=close.index)
    
    return entries, exits, short_entries, short_exits


def generate_dca_with_sell_signals(close, dca_interval_days=30, sell_threshold=0.15):
    """DCA with automatic profit-taking.
    
    Every dca_interval_days, buy a fixed amount.
    When price > DCA cost basis * (1 + sell_threshold), sell some.
    """
    entries = pd.Series(False, index=close.index)
    exits = pd.Series(False, index=close.index)
    
    # DCA schedule: every N days
    dca_dates = pd.date_range(start=close.index[0], end=close.index[-1], freq=f'{dca_interval_days}D')
    
    # Track position
    position = False
    cost_basis = 0
    holdings = 0
    
    results = []
    
    for i, date in enumerate(close.index):
        price = close.iloc[i]
        
        # Check if it's DCA day
        if date in dca_dates or (i > 0 and (date - dca_dates[dca_dates <= date][-1]).days >= dca_interval_days):
            if i > 0:
                days_since_last = (date - close.index[i-1]).days
                if days_since_last >= dca_interval_days:
                    entries.iloc[i] = True
                    holdings += 1
                    cost_basis = (cost_basis * (holdings - 1) + price) / holdings
        
        # Check sell condition
        if holdings > 0 and cost_basis > 0:
            gain = (price - cost_basis) / cost_basis
            if gain >= sell_threshold:
                exits.iloc[i] = True
                holdings -= 1
        
        results.append({
            'date': date,
            'price': price,
            'holdings': holdings,
            'cost_basis': cost_basis if holdings > 0 else 0,
        })
    
    return entries, exits, pd.DataFrame(results)


def generate_grid_signals(close, grid_levels=5, rebalance_pct=0.02):
    """Simple grid strategy for ranging markets.
    
    Set grid levels, rebalance when price crosses levels.
    Good for sideways markets.
    """
    # Calculate grid based on recent range
    lookback = 30
    recent_high = close.rolling(lookback).max().iloc[-1]
    recent_low = close.rolling(lookback).min().iloc[-1]
    
    grid_step = (recent_high - recent_low) / (grid_levels + 1)
    
    entries = pd.Series(False, index=close.index)
    exits = pd.Series(False, index=close.index)
    
    last_grid_position = 0
    
    for i in range(grid_levels + 1):
        level_price = recent_low + grid_step * i
        
        # When price crosses level i upward = sell some
        # When price crosses level i downward = buy some
        pass  # Simplified for now
    
    return entries, exits


def calculate_dca_baseline(close, interval_days=30, invest_amount=100):
    """Calculate DCA baseline returns."""
    dca_dates = pd.date_range(start=close.index[0], end=close.index[-1], freq=f'{interval_days}D')
    
    total_invested = 0
    total_btc = 0
    
    for date in dca_dates:
        # Find closest price
        idx = close.index.get_indexer([date], method='nearest')[0]
        if idx < len(close):
            price = close.iloc[idx]
            total_btc += invest_amount / price
            total_invested += invest_amount
    
    final_price = close.iloc[-1]
    final_value = total_btc * final_price
    
    return {
        'total_invested': total_invested,
        'total_btc': total_btc,
        'final_value': final_value,
        'total_return': (final_value - total_invested) / total_invested * 100,
    }
