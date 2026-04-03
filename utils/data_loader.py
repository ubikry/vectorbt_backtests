"""Data loader utilities for multiple data sources.

Key API:
    loader = DataLoader(symbol="BTCUSDT", interval="1d")

    # Smart load — downloads & merges missing data automatically
    df = loader.ensure_data(start=datetime(2021, 4, 1), end=datetime(2026, 3, 31))
    df = loader.ensure_data(days_ago=1825)   # last ~5 years, auto-download if needed

    # Query coverage (no download)
    cov = loader.get_coverage()              # (first_date, last_date, row_count)

    # Plain load (no download, uses cache only, returns sample if no cache)
    df = loader.load()                       # last 365 days from cache

    # Force re-download
    loader.download(start=..., end=...)      # replaces cache entirely
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import config


class DataLoader:
    """Unified data loader interface supporting ccxt, binance, and local files.

    Usage::

        loader = DataLoader(symbol="BTCUSDT", interval="1d")

        # Ensure you have data from 2021 to 2026 (auto-downloads if missing, merges if partial)
        df = loader.ensure_data(start=datetime(2021, 4, 1), end=datetime(2026, 3, 31))

        # Ensure last N days (auto-downloads if needed)
        df = loader.ensure_data(days_ago=1825)

        # Just check what's cached
        first, last, n = loader.get_coverage()
    """

    TIMEFRAME_MAP = {
        "1m": "1m", "5m": "5m", "15m": "15m",
        "1h": "1h", "4h": "4h", "1d": "1d",
    }

    def __init__(self, source=None, symbol=None, interval=None):
        self.source  = source  or config.DATA_SOURCE
        self.symbol  = symbol  or config.SYMBOL
        self.interval = interval or config.INTERVAL
        self._cache_file = config.RAW_DATA_DIR / f"{self.symbol}_{self.interval}.parquet"

    # ── Public API ──────────────────────────────────────────────────────────────

    def ensure_data(self, start=None, end=None, days_ago=None, verbose=True):
        """Ensure data covers [start, end] and return that slice.

        Logic:
            1. Read existing cache (if any)
            2. If cache is missing or shorter than needed, fetch from Binance via ccxt
            3. Merge fetched data with existing cache (union, dedup by index)
            4. Save merged result to cache
            5. Return filtered slice [start, end]

        Args:
            start: Start datetime. If None, defaults to (now - days_ago).
            end:   End datetime. Defaults to now.
            days_ago: Alternative to start; sets start = now - days_ago.
            verbose: Print progress messages.

        Returns:
            pd.DataFrame indexed by Date, covering [start, end].
            If the requested range is entirely outside available data, returns
            the best available slice (may be empty).
        """
        end_dt = pd.Timestamp(end) if end else pd.Timestamp(datetime.now())
        if days_ago is not None:
            start_dt = end_dt - timedelta(days=days_ago)
        else:
            start_dt = pd.Timestamp(start) if start else (end_dt - timedelta(days=365))

        start_dt = start_dt.tz_localize(None) if start_dt.tz else start_dt
        end_dt   = end_dt.tz_localize(None)   if end_dt.tz   else end_dt

        existing_df = self._read_cache(silent=True)
        cache_start, cache_end, cache_rows = self._parse_coverage(existing_df)

        need_start = start_dt
        need_end   = end_dt

        if verbose:
            if cache_df := existing_df:
                print(f"[{self.symbol}] Cache: {cache_start.date()} ~ {cache_end.date()}  ({cache_rows} rows)")
            else:
                print(f"[{self.symbol}] No cache — will download full range")

        # Decide whether to download
        should_fetch = False
        if existing_df is None:
            should_fetch = True
            fetch_start, fetch_end = need_start, need_end
        else:
            # Check if cache covers the needed range (with 5-day grace margin)
            grace = timedelta(days=5)
            cache_ok = (cache_start <= need_start + grace) and (cache_end >= need_end - grace)
            if not cache_ok:
                should_fetch = True
                # Extend to cover [min(need, cache), max(need, cache)]
                fetch_start = min(need_start, cache_start)
                fetch_end   = max(need_end,   cache_end)

        if should_fetch:
            self._fetch_and_cache(fetch_start, fetch_end, verbose=verbose)

        # Reload merged cache
        df = self._read_cache(silent=True)
        if df is None:
            if verbose:
                print(f"[{self.symbol}] WARNING: download failed, returning empty DataFrame")
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        # Return the requested slice
        slice_ = df.loc[need_start:need_end]
        if verbose:
            print(f"[{self.symbol}] Loaded: {slice_.index[0].date() if len(slice_) else 'N/A'} ~ "
                  f"{slice_.index[-1].date() if len(slice_) else 'N/A'}  ({len(slice_)} rows)")
        return slice_

    def load(self, start=None, end=None, days=365, download=False):
        """Load data from cache only (no auto-download).

        This is the legacy method. For new code prefer `ensure_data()`.

        Args:
            start: Start datetime / date string.
            end:   End datetime / date string.
            days:  Days before `end` if start not given.
            download: If True and cache missing, fall back to ccxt (blocking download).
                      If False and cache missing, generates sample data.

        Returns:
            pd.DataFrame with columns [Open, High, Low, Close, Volume].
        """
        if self.source == "binance":
            return self._load_binance(start, end, days, download=download)
        elif self.source == "local":
            return self._load_local()
        else:
            raise ValueError(f"Unsupported source: {self.source}")

    def get_coverage(self):
        """Return (first_date, last_date, row_count) for the current cache.

        Returns:
            Tuple (pd.Timestamp, pd.Timestamp, int).
            If no cache exists, returns (None, None, 0).
        """
        df = self._read_cache(silent=True)
        return self._parse_coverage(df)

    def download(self, start=None, end=None, days=365):
        """Force re-download and replace cache entirely.

        Args:
            start: Start datetime.
            end:   End datetime.
            days:  Days before `end` if start not given.
        """
        end_dt   = pd.Timestamp(end) if end else pd.Timestamp(datetime.now())
        start_dt = pd.Timestamp(start) if start else (end_dt - timedelta(days=days))
        start_dt = start_dt.tz_localize(None) if start_dt.tz else start_dt
        end_dt   = end_dt.tz_localize(None)   if end_dt.tz   else end_dt
        self._fetch_and_cache(start_dt, end_dt, verbose=True, replace=True)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _cache_file(self):
        return self._cache_file

    def _read_cache(self, silent=False):
        if not self._cache_file.exists():
            return None
        try:
            df = pd.read_parquet(self._cache_file)
            if df.empty:
                return None
            return df
        except Exception:
            return None

    def _parse_coverage(self, df):
        if df is None or df.empty:
            return None, None, 0
        return df.index.min(), df.index.max(), len(df)

    def _fetch_and_cache(self, start, end, verbose=True, replace=False):
        """Fetch [start, end] from Binance via ccxt and merge/replace cache."""
        import ccxt

        start_ts = int(start.timestamp() * 1000)
        end_ts   = int(end.timestamp()   * 1000)
        timeframe = self.TIMEFRAME_MAP.get(self.interval, "1d")

        symbol = self.symbol
        if symbol.endswith("USDT"):
            symbol = symbol.replace("USDT", "/USDT")

        session = ccxt.binance({"options": {"defaultType": "spot"}})
        proxy = "http://127.0.0.1:7890"
        session.proxies  = {"http": proxy, "https": proxy}
        session.enable_rate_limit = True

        if verbose:
            print(f"[{self.symbol}] Downloading {start.date()} ~ {end.date()} via Binance...")

        all_ohlcv = []
        current_since = start_ts

        while True:
            ohlcv = session.fetch_ohlcv(symbol, timeframe, since=current_since, limit=1000)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            last_ts = ohlcv[-1][0]
            if last_ts >= end_ts or len(ohlcv) < 1000:
                break
            current_since = last_ts + 1

        if not all_ohlcv:
            if verbose:
                print(f"[{self.symbol}] No data returned from Binance.")
            return

        df_new = pd.DataFrame(
            all_ohlcv,
            columns=["timestamp", "Open", "High", "Low", "Close", "Volume"]
        )
        df_new["Date"] = pd.to_datetime(df_new["timestamp"], unit="ms").dt.tz_localize(None)
        df_new = df_new.drop(columns=["timestamp"]).set_index("Date")
        df_new = df_new[~df_new.index.duplicated(keep="first")].sort_index()
        df_new = df_new[df_new.index < pd.Timestamp(end_ts, unit="ms").tz_localize(None)]

        # Merge with existing cache
        if replace:
            df_final = df_new
        else:
            existing = self._read_cache(silent=True)
            if existing is not None:
                df_final = pd.concat([existing, df_new]).drop_duplicates()
                df_final = df_final[~df_final.index.duplicated(keep="first")].sort_index()
            else:
                df_final = df_new

        df_final.to_parquet(self._cache_file)
        if verbose:
            print(f"[{self.symbol}] Saved {len(df_final)} rows "
                  f"({df_final.index.min().date()} ~ {df_final.index.max().date()}) "
                  f"to {self._cache_file.name}")

    def _load_binance(self, start=None, end=None, days=365, download=False):
        """Legacy load: cache-only, optionally download."""
        cache_file = self._cache_file

        if cache_file.exists():
            df = pd.read_parquet(cache_file)
            return self._filter_date(df, start, end, days)

        if download:
            try:
                end_dt   = pd.Timestamp(end) if end else pd.Timestamp(datetime.now())
                start_dt = pd.Timestamp(start) if start else (end_dt - timedelta(days=days))
                self._fetch_and_cache(start_dt, end_dt, verbose=True)
                if cache_file.exists():
                    df = pd.read_parquet(cache_file)
                    return self._filter_date(df, start, end, days)
            except Exception as e:
                print(f"CCXT fetch failed: {e}, using sample data")

        return self._generate_sample_data(start, end, days)

    def _load_local(self):
        files = list(config.RAW_DATA_DIR.glob(f"*{self.symbol.replace('USDT', '')}*.parquet"))
        if files:
            return pd.read_parquet(files[0])
        raise FileNotFoundError(f"No data file found for {self.symbol}")

    def _filter_date(self, df, start, end, days):
        if start is None:
            start = df.index.max() - timedelta(days=days)
        if end is None:
            end = df.index.max()
        start = pd.Timestamp(start)
        end   = pd.Timestamp(end)
        if df.index.tz is not None:
            start = start.tz_localize(df.index.tz)
            end   = end.tz_localize(df.index.tz)
        return df.loc[start:end]

    def _generate_sample_data(self, start=None, end=None, days=365):
        if start is None:
            end   = datetime.now()
            start = end - timedelta(days=days)
        n = int(days * 24 / 24)
        if "m" in self.interval:
            n = int(days * 24 * 60 / int(self.interval.replace("m", "")))
        elif "d" in self.interval:
            n = int(days / int(self.interval.replace("d", "")))
        dt_index = pd.date_range(start=start, end=end, periods=n, tz="UTC")
        np.random.seed(42)
        returns = np.random.normal(0.0005, 0.02, n)
        price   = 50000 * np.exp(np.cumsum(returns))
        df = pd.DataFrame(index=dt_index)
        df.index.name = "Date"
        df["Open"]   = price * (1 + np.random.uniform(-0.005, 0.005, n))
        df["High"]   = price * (1 + np.random.uniform(0.005,  0.015,  n))
        df["Low"]    = price * (1 + np.random.uniform(-0.015, -0.005,  n))
        df["Close"]  = price
        df["Volume"] = np.random.uniform(1000, 5000, n) * price / 50000
        return df

    def save(self, df, filename=None):
        filepath = config.RAW_DATA_DIR / (filename or f"{self.symbol}_{self.interval}.parquet")
        df.to_parquet(filepath)
        return filepath


# ── Convenience functions ──────────────────────────────────────────────────────

def load_binance_data(symbol, interval, start_date, end_date=None):
    """Load Binance data (legacy convenience wrapper)."""
    loader = DataLoader(source="binance", symbol=symbol, interval=interval)
    return loader.ensure_data(start=start_date, end=end_date)


def batch_ensure_data(symbols, interval, start, end, verbose=True):
    """Ensure data coverage for multiple symbols.

    Args:
        symbols:  List of trading pair symbols, e.g. ["BTCUSDT", "ETHUSDT"]
        interval: Timeframe, e.g. "1d"
        start:    Start datetime
        end:      End datetime
        verbose:  Print per-symbol progress

    Returns:
        dict mapping symbol -> DataFrame
    """
    results = {}
    for sym in symbols:
        loader = DataLoader(symbol=sym, interval=interval)
        cov_first, cov_last, cov_n = loader.get_coverage()
        if verbose:
            if cov_first is not None:
                print(f"[{sym}] Currently cached: {cov_first.date()} ~ {cov_last.date()} ({cov_n} rows)  "
                      f"— need {pd.Timestamp(start).date()} ~ {pd.Timestamp(end).date()}")
            else:
                print(f"[{sym}] No cache — need {pd.Timestamp(start).date()} ~ {pd.Timestamp(end).date()}")
        df = loader.ensure_data(start=start, end=end, verbose=verbose)
        results[sym] = df
    return results
