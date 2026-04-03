"""Single asset backtest framework."""

import pandas as pd
import vectorbt as vbt
import config
from utils.data_loader import DataLoader
from utils.indicators import calculate_rsi, calculate_macd, calculate_bollinger_bands


def interval_to_freq(interval):
    """Convert interval string to vectorbt frequency string."""
    mapping = {
        "1m": "1Min",
        "5m": "5Min",
        "15m": "15Min",
        "1h": "1H",
        "4h": "4H",
        "1d": "1D",
    }
    return mapping.get(interval, "1H")


def run_backtest(symbol=None, interval=None, strategy=None, start=None, end=None):
    """Single asset backtest framework.

    Args:
        symbol: Trading pair (default from config)
        interval: Timeframe (default from config)
        strategy: Strategy name (rsi, macd, bollinger, etc.)
        start: Start date
        end: End date

    Returns:
        vectorbt.Portfolio
    """
    symbol = symbol or config.SYMBOL
    interval = interval or config.INTERVAL

    # Load data
    loader = DataLoader(source="binance", symbol=symbol, interval=interval)
    data = loader.load(start=start, end=end)

    close = data["Close"]

    # Generate signals based on strategy
    if strategy == "rsi":
        rsi = calculate_rsi(close, period=14)
        entries = rsi < 30  # Buy when oversold
        exits = rsi > 70    # Sell when overbought

    elif strategy == "macd":
        macd = calculate_macd(close)
        entries = macd["histogram"] > 0
        exits = macd["histogram"] < 0

    elif strategy == "bollinger":
        bb = calculate_bollinger_bands(close, period=20, std_dev=2)
        entries = close < bb["lower"]  # Buy at lower band
        exits = close > bb["middle"]   # Sell at middle band

    elif strategy == "buy_hold":
        entries = pd.Series(True, index=close.index)
        exits = pd.Series(False, index=close.index)
        entries.iloc[0] = True
        exits.iloc[-1] = True

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Run backtest with VectorBT
    pf = vbt.Portfolio.from_signals(
        close,
        entries=entries,
        exits=exits,
        init_cash=config.INITIAL_CASH,
        commission=config.COMMISSION,
        slippage=config.SLIPPAGE,
        freq=interval_to_freq(interval)
    )

    print(f"\n=== Backtest Results: {strategy.upper()} on {symbol} ===")
    print(f"Period: {data.index[0].strftime('%Y-%m-%d')} to {data.index[-1].strftime('%Y-%m-%d')}")
    print(pf.stats())

    return pf


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Single asset backtest")
    parser.add_argument("--strategy", type=str, default="rsi", choices=["rsi", "macd", "bollinger", "buy_hold"])
    parser.add_argument("--symbol", type=str, default=config.SYMBOL)
    parser.add_argument("--interval", type=str, default=config.INTERVAL)
    parser.add_argument("--days", type=int, default=365)

    args = parser.parse_args()

    from datetime import datetime, timedelta
    start = datetime.now() - timedelta(days=args.days)

    pf = run_backtest(
        symbol=args.symbol,
        interval=args.interval,
        strategy=args.strategy,
        start=start
    )

    # Save results
    fig = pf.plot()
    fig.savefig(config.FIGURES_DIR / f"{args.strategy}_{args.symbol}.png", dpi=150, bbox_inches="tight")
    print(f"\nChart saved to {config.FIGURES_DIR / f'{args.strategy}_{args.symbol}.png'}")
