"""Portfolio analysis utilities."""

import numpy as np
import pandas as pd
import vectorbt as vbt


def analyze_portfolio(pf):
    """Analyze portfolio performance.

    Args:
        pf: vectorbt.Portfolio

    Returns:
        dict with performance metrics
    """
    stats = pf.stats()

    metrics = {
        "total_return": stats["Total Return [%]"],
        "sharpe_ratio": stats["Sharpe Ratio"],
        "sortino_ratio": stats["Sortino Ratio"],
        "max_drawdown": stats["Max Drawdown [%]"],
        "win_rate": stats["Win Rate [%]"],
        "profit_factor": stats["Profit Factor"],
        "total_trades": stats["Total Trades"],
        "avg_trade": stats["Avg Trade [%]"],
    }

    return metrics


def compare_strategies(results_dict, plot=True):
    """Compare multiple strategy results.

    Args:
        results_dict: dict of {name: portfolio}
        plot: whether to generate comparison plot

    Returns:
        pd.DataFrame with comparison metrics
    """
    comparison = []

    for name, pf in results_dict.items():
        stats = pf.stats()
        comparison.append({
            "Strategy": name,
            "Total Return [%]": stats["Total Return [%]"],
            "Sharpe Ratio": stats["Sharpe Ratio"],
            "Max Drawdown [%]": stats["Max Drawdown [%]"],
            "Win Rate [%]": stats["Win Rate [%]"],
            "Total Trades": stats["Total Trades"],
            "Profit Factor": stats["Profit Factor"],
        })

    df = pd.DataFrame(comparison)
    df = df.set_index("Strategy")

    if plot:
        df[["Total Return [%]", "Sharpe Ratio", "Max Drawdown [%]"]].plot(
            kind="bar", figsize=(12, 6), title="Strategy Comparison"
        )

    return df


def calculate_metrics(returns, risk_free_rate=0.0):
    """Calculate risk-adjusted performance metrics.

    Args:
        returns: pd.Series of returns
        risk_free_rate: annual risk-free rate

    Returns:
        dict of metrics
    """
    total_return = (1 + returns).prod() - 1
    annual_return = (1 + total_return) ** (252 / len(returns)) - 1
    annual_volatility = returns.std() * np.sqrt(252)
    sharpe = (annual_return - risk_free_rate) / annual_volatility if annual_volatility > 0 else 0

    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()

    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
        "calmar_ratio": annual_return / abs(max_drawdown) if max_drawdown != 0 else np.inf,
    }


def plot_equity_curves(portfolios_dict, title="Equity Curves"):
    """Plot equity curves for multiple portfolios.

    Args:
        portfolios_dict: dict of {name: portfolio}
        title: plot title
    """
    import matplotlib.pyplot as plt

    plt.figure(figsize=(14, 7))

    for name, pf in portfolios_dict.items():
        equity = pf.value()
        plt.plot(equity, label=name)

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value (USDT)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


def plot_drawdown(portfolio, title="Drawdown"):
    """Plot drawdown chart.

    Args:
        portfolio: vectorbt.Portfolio
        title: plot title
    """
    import matplotlib.pyplot as plt

    plt.figure(figsize=(14, 5))

    drawdown = portfolio.drawdown()
    plt.fill_between(drawdown.index, drawdown.values * 100, 0, alpha=0.3, color="red")
    plt.plot(drawdown.index, drawdown.values * 100, color="red", linewidth=0.5)

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Drawdown (%)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
