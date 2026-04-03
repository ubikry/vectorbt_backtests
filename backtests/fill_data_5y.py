"""Download/fill missing historical data for top 20 coins from 2021-04 to 2026-03."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import pandas as pd
from datetime import datetime, timedelta
from utils.data_loader import DataLoader

COINS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT",
    "SOLUSDT", "DOGEUSDT", "DOTUSDT", "MATICUSDT", "LTCUSDT",
    "SHIBUSDT", "TRXUSDT", "AVAXUSDT", "UNIUSDT", "LINKUSDT",
    "ATOMUSDT", "XLMUSDT", "ETCUSDT", "NEARUSDT", "BCHUSDT",
]

# Target: 2021-04-01 to 2026-03-31
TARGET_START = datetime(2021, 4, 1)
TARGET_END   = datetime(2026, 3, 31)

for coin in COINS:
    cache_file = Path("data/raw") / f"{coin}_1d.parquet"

    # Check what we already have
    if cache_file.exists():
        existing = pd.read_parquet(cache_file)
        existing_start = existing.index.min()
        existing_end   = existing.index.max()
        print(f"[{coin}] Already has: {existing_start.date()} ~ {existing_end.date()}  ({len(existing)} rows)")
    else:
        existing = None
        existing_start = None
        existing_end = None
        print(f"[{coin}] No cache file, will download full period")

    # Determine what needs to be fetched
    need_start = min(TARGET_START, existing_start) if existing_start else TARGET_START
    need_end   = max(TARGET_END,   existing_end)   if existing_end   else TARGET_END

    # Check: do we have data starting from TARGET_START (with some tolerance)?
    # We need at least 80% of the target period (1825 days * 0.8 = 1460 days)
    if existing is not None:
        existing_start = existing.index.min()
        coverage = (existing_end - existing_start).days
        # Check if we have data from approximately TARGET_START (within 30 days)
        if (existing_start - pd.Timestamp(TARGET_START)).days <= 30 and coverage >= 1460:
            print(f"  -> Sufficient coverage ({coverage} days from {existing_start.date()}), skipping")
            continue
        else:
            print(f"  -> Existing: {existing_start.date()} ~ {existing_end.date()} ({coverage} days), "
                  f"need from {TARGET_START.date()}, fetching extended range...")

    # Fetch missing data
    print(f"  -> Fetching {coin} from {need_start.date()} to {need_end.date()} ...")
    try:
        loader = DataLoader(source="binance", symbol=coin, interval="1d")
        # Build a proper date range query: fetch full 5-year range
        since_ts = int(need_start.timestamp() * 1000)
        end_ts   = int(need_end.timestamp() * 1000)
        if df_new is None or len(df_new) == 0:
            print(f"  -> No data returned for {coin}")
            continue

        # Merge with existing if any
        if existing is not None:
            df_merged = pd.concat([existing, df_new]).drop_duplicates()
            df_merged = df_merged[~df_merged.index.duplicated(keep='first')]
            df_merged = df_merged.sort_index()
        else:
            df_merged = df_new

        df_merged.to_parquet(cache_file)
        print(f"  -> Saved {len(df_merged)} rows ({df_merged.index.min().date()} ~ {df_merged.index.max().date()})")
    except Exception as e:
        print(f"  -> ERROR: {e}")

    time.sleep(0.5)  # Be nice to the API

print("\nDone!")
