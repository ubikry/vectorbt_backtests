"""Top 20 coins MA parameter search with optional shorting.

Searches for the best single dual-MA (short MA, long MA) parameter combination
across the top 20 coins by market cap over ~3 years (2023-04-01 to 2026-03-31).

For each (short_ma, long_ma, allow_short) combo:
  - Run backtest on all 20 coins
  - Collect: total return, Sharpe, win rate vs B&H, max drawdown, trade count
  - Aggregate across coins: mean, median, win rate vs B&H

Outputs:
  - results/top20_param_search_results_{N}d.csv
  - results/figures/top20_ma_param_heatmap_{N}d.png
  - results/figures/top20_ma_param_ranking_{N}d.png
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime, timedelta
sys.path.insert(0, str(Path(__file__).parent.parent))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import vectorbt as vbt
from tqdm import tqdm

import config
from utils.data_loader import DataLoader
from strategies.custom.core_satellite_strategy import generate_ma_signals

# ── Top 20 coins by market cap (as of 2023-2026 era) ────────────────────────
TOP20_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT",
    "SOLUSDT", "DOGEUSDT", "DOTUSDT", "MATICUSDT", "LTCUSDT",
    "SHIBUSDT", "TRXUSDT", "AVAXUSDT", "UNIUSDT", "LINKUSDT",
    "ATOMUSDT", "XLMUSDT", "ETCUSDT", "NEARUSDT", "BCHUSDT",
]

# ── Parameter grid ─────────────────────────────────────────────────────────────
SHORT_MA_LIST = [5, 10, 15, 20, 25, 30]
LONG_MA_LIST  = [15, 20, 30, 40, 50, 60, 80, 100]
SHORT_MODE    = [False, True]   # no shorting vs with shorting

PARAM_COMBOS = [
    (s, l)
    for s in SHORT_MA_LIST
    for l in LONG_MA_LIST
    if s < l
]
print(f"Total parameter combos: {len(PARAM_COMBOS)} (short < long) x 2 short modes = {len(PARAM_COMBOS) * 2} runs")


# ── Helper: run single backtest ───────────────────────────────────────────────
def run_single_backtest(close, short_ma, long_ma, allow_short):
    freq = "1D"
    init_cash = config.INITIAL_CASH
    fees = config.COMMISSION
    slippage = config.SLIPPAGE

    entries, exits, short_entries, short_exits = generate_ma_signals(
        close, short_ma=short_ma, long_ma=long_ma, allow_short=allow_short
    )

    # B&H benchmark
    bh_entries = pd.Series(True, index=close.index)
    bh_exits   = pd.Series(False, index=close.index)
    bh_entries.iloc[0] = True
    bh_exits.iloc[-1]  = True

    pf = vbt.Portfolio.from_signals(
        close,
        entries=entries, exits=exits,
        short_entries=short_entries, short_exits=short_exits,
        init_cash=init_cash, fees=fees, slippage=slippage,
        freq=freq,
    )
    pf_bh = vbt.Portfolio.from_signals(
        close,
        entries=bh_entries, exits=bh_exits,
        init_cash=init_cash, fees=fees, slippage=slippage,
        freq=freq,
    )

    stats = pf.stats()
    bh_stats = pf_bh.stats()

    ret = stats["Total Return [%]"]
    bh_ret = bh_stats["Total Return [%]"]

    return {
        "return": ret,
        "bh_return": bh_ret,
        "excess_return": ret - bh_ret,
        "sharpe": stats["Sharpe Ratio"] if stats["Sharpe Ratio"] is not None else 0.0,
        "max_drawdown": stats["Max Drawdown [%]"],
        "total_trades": stats["Total Trades"],
        "win_rate": stats["Win Rate [%]"] if stats["Win Rate [%]"] is not None else 0.0,
        "final_value": stats["End Value"],
        "bh_final_value": bh_stats["End Value"],
    }


# ── Main search loop ───────────────────────────────────────────────────────────
def run_param_search(days=365):
    suffix = f"_{int(days)}d"
    results = []

    for allow_short in SHORT_MODE:
        mode_label = "with_short" if allow_short else "no_short"

        for short_ma, long_ma in PARAM_COMBOS:
            coin_results = []
            failures = []

            for symbol in tqdm(TOP20_SYMBOLS, desc=f"[{mode_label}] MA({short_ma},{long_ma})", leave=False):
                try:
                    loader = DataLoader(symbol=symbol, interval="1d")
                    df = loader.ensure_data(days_ago=days, verbose=False)
                    close = df["Close"]

                    res = run_single_backtest(close, short_ma, long_ma, allow_short)
                    res["symbol"] = symbol
                    res["short_ma"] = short_ma
                    res["long_ma"]  = long_ma
                    res["allow_short"] = allow_short
                    coin_results.append(res)
                except Exception as e:
                    failures.append((symbol, str(e)))

            if coin_results:
                df_c = pd.DataFrame(coin_results)
                agg = {
                    "symbol": "ALL",
                    "short_ma": short_ma,
                    "long_ma":  long_ma,
                    "allow_short": allow_short,
                    "mean_return": df_c["return"].mean(),
                    "median_return": df_c["return"].median(),
                    "mean_bh_return": df_c["bh_return"].mean(),
                    "mean_excess_return": df_c["excess_return"].mean(),
                    "win_rate_vs_bh": (df_c["excess_return"] > 0).mean() * 100,
                    "mean_sharpe": df_c["sharpe"].mean(),
                    "median_sharpe": df_c["sharpe"].median(),
                    "mean_max_drawdown": df_c["max_drawdown"].mean(),
                    "mean_total_trades": df_c["total_trades"].mean(),
                    "mean_win_rate": df_c["win_rate"].mean(),
                }
                results.append(agg)

                # Also save per-coin rows for later drill-down
                for _, row in df_c.iterrows():
                    results.append(row.to_dict())

            if failures:
                print(f"  FAILURES for MA({short_ma},{long_ma}) {mode_label}: {failures}")

    df_results = pd.DataFrame(results)
    agg_results = df_results[df_results["symbol"] == "ALL"].reset_index(drop=True)

    out_csv = config.RESULTS_DIR / f"top20_param_search_results{suffix}.csv"
    df_results.to_csv(out_csv, index=False)
    print(f"\nResults saved: {out_csv}")

    return df_results, agg_results


# ── Visualization ───────────────────────────────────────────────────────────────
def plot_results(agg_results, days=365):
    agg_results = agg_results.copy()
    agg_results["label"] = agg_results["short_ma"].astype(str) + "/" + agg_results["long_ma"].astype(str)
    agg_results["mode"]  = agg_results["allow_short"].map({False: "No Short", True: "With Short"})

    fig_dir = config.FIGURES_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_{int(days)}d"

    # ── 1. Heatmap: mean return per (short_ma, long_ma) for each mode ─────────
    fig_hm, axes_hm = plt.subplots(1, 2, figsize=(20, 8))

    for ax, mode_val, mode_label in zip(
        axes_hm,
        [False, True],
        ["No Shorting", "With Shorting"]
    ):
        subset = agg_results[agg_results["allow_short"] == mode_val]
        pivot  = subset.pivot_table(index="short_ma", columns="long_ma", values="mean_return")

        im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel("Long MA")
        ax.set_ylabel("Short MA")
        ax.set_title(f"{mode_label}: Mean Return (%) across 20 coins")

        # Annotate cells
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                        fontsize=8, color="black" if abs(val) < 50 else "white")

        plt.colorbar(im, ax=ax, label="Mean Return (%)")

    fig_hm.suptitle("Top 20 Coins MA Parameter Search — Mean Return Heatmap", fontsize=14, y=1.02)
    fig_hm.tight_layout()
    out_hm = fig_dir / f"top20_ma_param_heatmap{suffix}.png"
    fig_hm.savefig(out_hm, dpi=150, bbox_inches="tight")
    print(f"Heatmap saved: {out_hm}")

    # ── 2. Ranking: Top 15 combos per mode ─────────────────────────────────────
    fig_rank, axes_rank = plt.subplots(1, 2, figsize=(18, 10))

    for ax, mode_val, mode_label in zip(
        axes_rank,
        [False, True],
        ["No Shorting", "With Shorting"]
    ):
        subset = agg_results[agg_results["allow_short"] == mode_val].copy()
        subset = subset.sort_values("mean_excess_return", ascending=False).head(15)

        colors = []
        for _, row in subset.iterrows():
            if row["mean_excess_return"] > 0:
                colors.append("#4CAF50")
            else:
                colors.append("#F44336")

        bars = ax.barh(
            range(len(subset)),
            subset["mean_excess_return"].values,
            color=colors
        )
        ax.set_yticks(range(len(subset)))
        ax.set_yticklabels([f"MA({r['short_ma']},{r['long_ma']})" for _, r in subset.iterrows()])
        ax.set_xlabel("Mean Excess Return vs B&H (%)")
        ax.set_title(f"{mode_label}: Top 15 by Mean Excess Return")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.invert_yaxis()

        for bar, val in zip(bars, subset["mean_excess_return"].values):
            ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=8)

    fig_rank.suptitle("Top 20 Coins MA Parameter Search — Top 15 Ranking", fontsize=14)
    fig_rank.tight_layout()
    out_rank = fig_dir / f"top20_ma_param_ranking{suffix}.png"
    fig_rank.savefig(out_rank, dpi=150, bbox_inches="tight")
    print(f"Ranking saved: {out_rank}")

    # ── 3. Detailed comparison table (text + CSV summary) ─────────────────────
    # Print top 5 for each mode
    for mode_val, mode_label in [(False, "No Shorting"), (True, "With Shorting")]:
        print(f"\n{'='*80}")
        print(f"  {mode_label} — Top 10 by Mean Excess Return")
        print(f"{'='*80}")
        subset = agg_results[agg_results["allow_short"] == mode_val].sort_values(
            "mean_excess_return", ascending=False
        ).head(10)
        print(f"{'Short':>5} {'Long':>5} {'Mean Ret%':>10} {'BH Ret%':>10} {'Exc Ret%':>10} "
              f"{'Sharpe':>7} {'Win vs BH':>10} {'Trades':>7}")
        print("-" * 80)
        for _, r in subset.iterrows():
            print(f"{int(r['short_ma']):>5} {int(r['long_ma']):>5} "
                  f"{r['mean_return']:>9.1f}% {r['mean_bh_return']:>9.1f}% "
                  f"{r['mean_excess_return']:>9.1f}% {r['mean_sharpe']:>7.2f} "
                  f"{r['win_rate_vs_bh']:>9.1f}% {r['mean_total_trades']:>7.1f}")

    plt.show()


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Top 20 Coins MA Parameter Search")
    parser.add_argument("--days", type=int, default=365, help="Number of days to backtest (default: 365)")
    args = parser.parse_args()

    end_date   = datetime.now()
    start_date = end_date - timedelta(days=args.days)

    print("="*60)
    print("  Top 20 Coins MA Parameter Search")
    print("  Period: {} ~ {} ({} years)".format(
        start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"), round(args.days / 365, 1)))
    print("  Symbols:", ", ".join(TOP20_SYMBOLS))
    print("="*60)

    df_all, df_agg = run_param_search(days=args.days)
    plot_results(df_agg, days=args.days)
