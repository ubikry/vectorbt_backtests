"""Global configuration for vectorbt research project."""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# Data paths
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
FIGURES_DIR = RESULTS_DIR / "figures"

# Ensure directories exist
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, CACHE_DIR, FIGURES_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Data source settings
DATA_SOURCE = "binance"  # binance, bybit, local
SYMBOL = "BTCUSDT"
INTERVAL = "1h"  # 1m, 5m, 15m, 1h, 4h, 1d

# Backtest settings
INITIAL_CASH = 10000  # Initial capital in USDT
COMMISSION = 0.001  # 0.1% trading fee
SLIPPAGE = 0.0005  # 0.05% slippage

# VectorBT settings
vbt_settings = {
    "chunksize": None,  # Set to int for chunked processing of large data
    "run_mode": "light",  # light, full
}

# Logging
LOG_LEVEL = "INFO"
