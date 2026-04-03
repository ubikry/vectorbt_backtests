"""MA strategy backtest with buy-and-hold benchmark comparison."""

import argparse
import sys
from pathlib import Path
from datetime import datetime, timedelta

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import pandas as pd
import vectorbt as vbt

import config
from utils.data_loader import DataLoader
from strategies.momentum.ma_strategy import (
    generate_ma_signals,
    generate_dual_ma_signals,
    ma_optimize,
)


INTERVAL_MAP = {
    "1m": "1Min", "5m": "5Min", "15m": "15Min",
    "1h": "1H", "4h": "4H", "1d": "1D",
}


def run_ma_backtest(
    symbol,
    interval,
    ma_period,
    start,
    end=None,
    compare_benchmark=True,
):
    """Run MA strategy backtest.

    Args:
        symbol: Trading pair, e.g. 'BTCUSDT'
        interval: Timeframe, e.g. '1d', '4h'
        ma_period: MA period
        start: Start datetime
        end: End datetime
        compare_benchmark: Whether to run Buy&Hold comparison

    Returns:
        dict with 'strategy' and 'benchmark' portfolios
    """
    loader = DataLoader(source="binance", symbol=symbol, interval=interval)
    data = loader.load(start=start, end=end)
    close = data["Close"]

    freq = INTERVAL_MAP.get(interval, "1D")

    # MA strategy signals
    entries, exits = generate_ma_signals(close, ma_period=ma_period)

    pf_ma = vbt.Portfolio.from_signals(
        close,
        entries=entries,
        exits=exits,
        init_cash=config.INITIAL_CASH,
        fees=config.COMMISSION,
        slippage=config.SLIPPAGE,
        freq=freq,
    )

    print(f"\n{'='*60}")
    print(f"  MA Strategy  |  {symbol}  |  {interval}  |  Period={ma_period}")
    print(f"{'='*60}")
    print(f"Data: {data.index[0].strftime('%Y-%m-%d')} ~ {data.index[-1].strftime('%Y-%m-%d')}")
    print(f"Total bars: {len(data)}")
    print(f"\n--- MA Strategy ---")
    print(pf_ma.stats())

    result = {"strategy": pf_ma, "data": data}

    if compare_benchmark:
        entries_bh = pd.Series(True, index=close.index)
        exits_bh = pd.Series(False, index=close.index)
        entries_bh.iloc[0] = True
        exits_bh.iloc[-1] = True

        pf_bh = vbt.Portfolio.from_signals(
            close,
            entries=entries_bh,
            exits=exits_bh,
            init_cash=config.INITIAL_CASH,
            fees=config.COMMISSION,
            slippage=config.SLIPPAGE,
            freq=freq,
        )

        print(f"\n--- Buy & Hold Benchmark ---")
        print(pf_bh.stats())

        print(f"\n--- Comparison ---")
        ma_ret = pf_ma.stats()["Total Return [%]"]
        bh_ret = pf_bh.stats()["Total Return [%]"]
        ma_sharpe = pf_ma.stats()["Sharpe Ratio"]
        bh_sharpe = pf_bh.stats()["Sharpe Ratio"]
        print(f"MA ({ma_period}) Return: {ma_ret:.2f}%  |  B&H Return: {bh_ret:.2f}%")
        print(f"MA ({ma_period}) Sharpe: {ma_sharpe:.2f}  |  B&H Sharpe: {bh_sharpe:.2f}")
        result["benchmark"] = pf_bh

    return result


def plot_comparison(pf_ma, pf_bh, symbol, interval, ma_period, data):
    """Plot strategy vs benchmark equity curves."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    # Equity curve
    axes[0].plot(pf_bh.value(), label="Buy & Hold", color="gray", alpha=0.7, linewidth=1.5)
    axes[0].plot(pf_ma.value(), label=f"MA({ma_period})", color="blue", linewidth=1.5)
    axes[0].set_title(f"{symbol} {interval} | MA({ma_period}) vs Buy&Hold Equity Curve")
    axes[0].set_ylabel("Portfolio Value (USDT)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Drawdown
    dd_ma = pf_ma.drawdown()
    dd_bh = pf_bh.drawdown()
    axes[1].fill_between(dd_bh.index, dd_bh.values * 100, 0, alpha=0.3, color="gray", label="B&H")
    axes[1].fill_between(dd_ma.index, dd_ma.values * 100, 0, alpha=0.4, color="blue", label=f"MA({ma_period})")
    axes[1].set_title("Drawdown")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Price with MA
    close = data["Close"]
    ma = close.rolling(window=ma_period).mean()
    axes[2].plot(close.index, close.values, label="Close", color="black", linewidth=1)
    axes[2].plot(ma.index, ma.values, label=f"MA({ma_period})", color="orange", linewidth=1.5)
    axes[2].set_title("Price & Moving Average")
    axes[2].set_xlabel("Date")
    axes[2].set_ylabel("Price (USDT)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def run_optimization(symbol, interval, periods, start, end=None):
    """Run MA period optimization across multiple values."""
    loader = DataLoader(source="binance", symbol=symbol, interval=interval)
    data = loader.load(start=start, end=end)
    close = data["Close"]

    print(f"\nRunning MA optimization for {symbol} {interval} ...")
    results = ma_optimize(close, periods)
    results = results.sort_values("sharpe_ratio", ascending=False)

    print(f"\n{'='*60}")
    print(f"  MA Optimization  |  {symbol}  |  {interval}")
    print(f"{'='*60}")
    print(results.to_string())

    best = results.iloc[0]
    print(f"\nBest: MA({best.name})  Sharpe={best['sharpe_ratio']:.2f}  "
          f"Return={best['total_return']:.2f}%  DD={best['max_drawdown']:.2f}%")

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    results["total_return"].plot(ax=axes[0, 0], marker="o", title="Total Return (%)")
    results["sharpe_ratio"].plot(ax=axes[0, 1], marker="o", title="Sharpe Ratio")
    results["max_drawdown"].plot(ax=axes[1, 0], marker="o", title="Max Drawdown (%)")
    results["total_trades"].plot(ax=axes[1, 1], marker="o", title="Total Trades")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("MA Period")
    plt.suptitle(f"MA Optimization | {symbol} {interval}", fontsize=14)
    plt.tight_layout()
    return results, fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MA Strategy Backtest")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--interval", type=str, default="1d", choices=["1m", "5m", "15m", "1h", "4h", "1d"])
    parser.add_argument("--ma-period", type=int, dest="ma_period", default=10)
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--no-benchmark", action="store_true", dest="no_benchmark")
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--periods", type=str, default="5,10,20,30,50,100", help="Comma-separated MA periods for optimization")

    args = parser.parse_args()

    start = datetime.now() - timedelta(days=args.days)

    if args.optimize:
        periods = [int(p.strip()) for p in args.periods.split(",")]
        results_df, fig = run_optimization(
            symbol=args.symbol,
            interval=args.interval,
            periods=periods,
            start=start,
        )
        out_path = config.FIGURES_DIR / f"ma_optimize_{args.symbol}_{args.interval}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Chart saved: {out_path}")
    else:
        result = run_ma_backtest(
            symbol=args.symbol,
            interval=args.interval,
            ma_period=args.ma_period,
            start=start,
            compare_benchmark=not args.no_benchmark,
        )
        if "benchmark" in result:
            fig = plot_comparison(
                result["strategy"],
                result["benchmark"],
                args.symbol,
                args.interval,
                args.ma_period,
                result["data"],
            )
        else:
            fig = result["strategy"].plot()
        out_path = config.FIGURES_DIR / f"ma_{args.ma_period}_{args.symbol}_{args.interval}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"\nChart saved: {out_path}")
