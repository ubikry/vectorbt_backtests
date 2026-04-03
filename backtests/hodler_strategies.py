"""Backtest for Core+Satellite and DCA strategies for BTC Hodlers."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import vectorbt as vbt

import config
from utils.data_loader import DataLoader
from strategies.custom.core_satellite_strategy import (
    generate_core_satellite_signals,
    calculate_dca_baseline,
)


def backtest_core_satellite(close, short_ma=10, long_ma=50, satellite_ratio=0.2, init_cash=10000):
    """Backtest Core+Satellite strategy.
    
    - 80% core always holds (equivalent to Buy&Hold)
    - 20% satellite trades on MA crossovers
    """
    freq = "1D"
    
    entries, exits, position_size = generate_core_satellite_signals(
        close, short_ma=short_ma, long_ma=long_ma, satellite_ratio=satellite_ratio
    )
    
    # Core position: always 80% invested
    core_size = 1 - satellite_ratio
    entries_core = pd.Series(True, index=close.index)
    exits_core = pd.Series(False, index=close.index)
    
    pf_core = vbt.Portfolio.from_signals(
        close,
        entries=entries_core,
        exits=exits_core,
        init_cash=init_cash * core_size,
        fees=config.COMMISSION,
        freq=freq,
    )
    
    # Satellite position: trades on signals
    pf_satellite = vbt.Portfolio.from_signals(
        close,
        entries=entries,
        exits=exits,
        init_cash=init_cash * satellite_ratio,
        fees=config.COMMISSION,
        freq=freq,
    )
    
    # Combined portfolio value
    combined_value = pf_core.value().fillna(0) + pf_satellite.value().fillna(0)
    
    return {
        'core': pf_core,
        'satellite': pf_satellite,
        'combined': combined_value,
        'close': close,
    }


def backtest_dca_with_takeprofit(close, interval_days=30, sell_threshold=0.15, init_cash=10000, dca_amount=100):
    """Backtest DCA with take-profit strategy.
    
    - Every interval_days, buy $dca_amount worth of BTC
    - When profit > sell_threshold, sell 50% of holdings
    """
    freq = "1D"
    entries = pd.Series(False, index=close.index)
    exits = pd.Series(False, index=close.index)
    
    # DCA schedule
    dca_dates = pd.date_range(start=close.index[0], end=close.index[-1], freq=f'{interval_days}D')
    
    # Find DCA dates in data
    for date in dca_dates:
        idx = close.index.get_indexer([date], method='ffill')[0]
        if idx < len(close) - 1:
            entries.iloc[idx] = True
    
    # Track trades for take-profit
    trades_log = []
    holdings = 0
    avg_cost = 0
    
    for i in range(len(close)):
        price = close.iloc[i]
        
        if holdings > 0 and avg_cost > 0:
            profit_pct = (price - avg_cost) / avg_cost
            if profit_pct >= sell_threshold:
                exits.iloc[i] = True
                trades_log.append({
                    'date': close.index[i],
                    'price': price,
                    'profit_pct': profit_pct,
                    'action': 'sell'
                })
                holdings *= 0.5  # Sell half
    
    pf = vbt.Portfolio.from_signals(
        close,
        entries=entries,
        exits=exits,
        init_cash=init_cash,
        fees=config.COMMISSION,
        freq=freq,
    )
    
    return {
        'portfolio': pf,
        'entries': entries,
        'exits': exits,
        'close': close,
    }


def plot_hodler_strategies(results_dict, title="Hodler Strategy Comparison"):
    """Plot comparison of different hodler strategies."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    
    colors = {
        'Buy&Hold': '#888888',
        'Core+Satellite': '#2E86AB',
        'DCA+TakeProfit': '#A23B72',
    }
    
    # Plot 1: Portfolio Value
    ax = axes[0]
    for name, result in results_dict.items():
        if 'combined' in result:
            ax.plot(result['combined'].index, result['combined'].values, 
                   label=name, color=colors.get(name, 'blue'), linewidth=1.5)
        elif 'portfolio' in result:
            ax.plot(result['portfolio'].value().index, result['portfolio'].value().values,
                   label=name, color=colors.get(name, 'blue'), linewidth=1.5)
    
    ax.set_title(f"{title} - Portfolio Value")
    ax.set_ylabel("Value (USDT)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Drawdown
    ax = axes[1]
    for name, result in results_dict.items():
        if 'combined' in result:
            dd = (result['combined'] / result['combined'].cummax() - 1) * 100
            ax.fill_between(dd.index, dd.values, 0, alpha=0.3, label=name, color=colors.get(name, 'blue'))
    
    ax.set_title("Drawdown (%)")
    ax.set_ylabel("Drawdown (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Price
    ax = axes[2]
    ax.plot(results_dict['Buy&Hold']['close'].index, results_dict['Buy&Hold']['close'].values,
           color='black', linewidth=1, label='BTC Price')
    ax.set_title("BTC Price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USDT)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description="Hodler Strategy Backtest")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--interval", type=str, default="1d")
    parser.add_argument("--days", type=int, default=730)
    args = parser.parse_args()
    
    # Load data
    loader = DataLoader(source="binance", symbol=args.symbol, interval=args.interval)
    data = loader.load()
    close = data["Close"]
    
    print("=" * 60)
    print("  BTC 屯币策略对比回测")
    print("=" * 60)
    print(f"数据: {data.index[0].date()} ~ {data.index[-1].date()}")
    print(f"数据量: {len(data)} 天")
    print()
    
    # 1. Buy & Hold (基准)
    entries_bh = pd.Series(True, index=close.index)
    exits_bh = pd.Series(False, index=close.index)
    pf_bh = vbt.Portfolio.from_signals(
        close, entries_bh, exits_bh,
        init_cash=10000, fees=config.COMMISSION, freq="1D"
    )
    
    bh_result = {
        'combined': pf_bh.value(),
        'close': close,
    }
    
    print("=" * 60)
    print("1. Buy & Hold (买入持有)")
    print("-" * 60)
    print(pf_bh.stats())
    print()
    
    # 2. Core + Satellite (80%持有 + 20%波段)
    print("=" * 60)
    print("2. Core + Satellite (80%持有 + 20%波段)")
    print("-" * 60)
    cs_result = backtest_core_satellite(close, short_ma=20, long_ma=50, satellite_ratio=0.2)
    print(f"Core Position Stats:")
    print(cs_result['core'].stats())
    print()
    print(f"Satellite Position Stats:")
    print(cs_result['satellite'].stats())
    print()
    
    # 3. DCA with Take-Profit
    print("=" * 60)
    print("3. DCA + Take-Profit (定投 + 15%止盈)")
    print("-" * 60)
    dca_result = backtest_dca_with_takeprofit(close, interval_days=30, sell_threshold=0.15)
    print(f"DCA Stats:")
    print(dca_result['portfolio'].stats())
    print()
    
    # Summary comparison
    print("=" * 60)
    print("策略对比总结")
    print("=" * 60)
    
    strategies = {
        'Buy&Hold': pf_bh.stats(),
        'Core+Satellite': {
            'Total Return [%]': (cs_result['combined'].iloc[-1] / cs_result['combined'].iloc[0] - 1) * 100,
            'Sharpe Ratio': cs_result['core'].stats()['Sharpe Ratio'] if cs_result['core'].stats()['Sharpe Ratio'] else 0,
        },
    }
    
    print(f"{'策略':<20} {'总收益':>12} {'夏普比率':>10} {'最大回撤':>10}")
    print("-" * 60)
    
    bh_ret = pf_bh.stats()["Total Return [%]"]
    bh_sharpe = pf_bh.stats()["Sharpe Ratio"]
    bh_dd = pf_bh.stats()["Max Drawdown [%]"]
    print(f"{'Buy&Hold':<20} {bh_ret:>11.2f}% {bh_sharpe:>10.2f} {bh_dd:>9.2f}%")
    
    cs_ret = (cs_result['combined'].iloc[-1] / cs_result['combined'].iloc[0] - 1) * 100
    cs_sharpe = cs_result['core'].stats()['Sharpe Ratio'] or 0
    cs_dd = ((cs_result['combined'] / cs_result['combined'].cummax()) - 1).min() * 100
    print(f"{'Core+Satellite':<20} {cs_ret:>11.2f}% {cs_sharpe:>10.2f} {cs_dd:>9.2f}%")
    
    dca_ret = dca_result['portfolio'].stats()["Total Return [%]"]
    dca_sharpe = dca_result['portfolio'].stats()["Sharpe Ratio"] or 0
    dca_dd = dca_result['portfolio'].stats()["Max Drawdown [%]"]
    print(f"{'DCA+TakeProfit':<20} {dca_ret:>11.2f}% {dca_sharpe:>10.2f} {dca_dd:>9.2f}%")
    
    print()
    
    # Plot
    all_results = {
        'Buy&Hold': bh_result,
        'Core+Satellite': cs_result,
        'DCA+TakeProfit': dca_result,
    }
    
    fig = plot_hodler_strategies(all_results, title=f"{args.symbol} 屯币策略对比")
    
    out_path = config.FIGURES_DIR / f"hodler_strategies_{args.symbol}_{args.interval}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"图表已保存: {out_path}")
    
    return all_results


if __name__ == "__main__":
    main()
