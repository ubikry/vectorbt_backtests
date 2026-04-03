# BTC VectorBT 策略研究项目

使用 [VectorBT](https://vectorbt.dev/) 研究 BTC 量化交易策略的项目。

## 项目结构

```
vectorbt/
├── README.md
├── requirements.txt
├── config.py                 # 全局配置文件
├── data/                     # 数据目录
│   ├── raw/                  # 原始数据 (下载的原始数据)
│   ├── processed/            # 处理后的数据
│   └── cache/                # 缓存数据
├── strategies/               # 策略目录
│   ├── momentum/             # 动量策略
│   │   ├── rsi_strategy.py
│   │   └── macd_strategy.py
│   ├── mean_reversion/       # 均值回归策略
│   │   ├── bollinger_strategy.py
│   │   └── pair_trading.py
│   ├── breakout/             # 突破策略
│   │   ├── atr_breakout.py
│   │   └── channel_breakout.py
│   ├── grid/                 # 网格策略
│   │   └── grid_bot.py
│   └── custom/               # 自定义策略
├── backtests/                # 回测脚本
│   ├── single_asset.py       # 单资产回测
│   └── multi_asset.py        # 多资产回测
├── analysis/                 # 分析工具
│   └── notebooks/            # Jupyter notebooks
├── results/                  # 回测结果
│   └── figures/              # 可视化图表
└── utils/                    # 工具函数
    ├── data_loader.py        # 数据加载
    ├── indicators.py         # 技术指标
    └── portfolio.py         # 组合分析
```

## 目录说明

### data/
- **raw/**: 从交易所下载的原始 K 线数据
- **processed/**: 经过清洗和格式化的数据
- **cache/**: VectorBT 缓存的数据文件

### strategies/
按策略类型分类，每个策略独立目录

- **momentum/**: 动量策略 (RSI, MACD, ADX 等)
- **mean_reversion/**: 均值回归策略 (布林带, 配对交易等)
- **breakout/**: 突破策略 (ATR 突破, 通道突破等)
- **grid/**: 网格交易策略
- **custom/**: 自定义和实验性策略

### backtests/
- **single_asset.py**: 单币种回测框架
- **multi_asset.py**: 多币种组合回测

### analysis/notebooks/
- Jupyter notebooks 用于交互式策略分析和可视化

### results/
- 回测产生的指标和图表存储位置
- **figures/**: 生成的图表文件

### utils/
- **data_loader.py**: 统一的数据加载接口，支持多个数据源
- **indicators.py**: 常用技术指标封装
- **portfolio.py**: 组合绩效分析工具

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置

编辑 `config.py` 设置:
- 数据源 (Binance, Bybit 等)
- 回测参数
- 输出目录

### 3. 运行回测

```bash
python backtests/single_asset.py
```

### 4. 查看结果

结果保存在 `results/` 目录，包括:
- 收益曲线图
- 回撤分析
- 交易统计

## 常用命令

```bash
# 运行单策略回测
python backtests/single_asset.py --strategy rsi

# 运行多策略对比
python backtests/multi_asset.py

# 生成分析报告
python analysis/generate_report.py
```

## 策略开发指南

1. 在 `strategies/` 下创建新目录
2. 实现策略类，继承基础接口
3. 在 `backtests/` 中调用测试
4. 结果自动保存到 `results/`

## 数据源

项目支持以下数据源:
- **Binance**: 主要数据源，支持 Spot 和 Futures
- **Bybit**: 备用数据源
- **Local**: 本地 CSV/Parquet 文件

## License

MIT

---

## 均线策略 (MA Strategy)

基于简单移动平均线的趋势跟踪策略: 价格上穿 MA 买入，下穿 MA 卖出。

### 安装依赖

```bash
pip install -r requirements.txt
```

### 基本用法

```bash
# BTC 10日均线，日K
python backtests/ma_backtest.py --symbol BTCUSDT --interval 1d --ma-period 10

# ETH 20日均线，4小时K
python backtests/ma_backtest.py --symbol ETHUSDT --interval 4h --ma-period 20

# 不带 B&H 对比
python backtests/ma_backtest.py --symbol BTCUSDT --interval 1d --ma-period 10 --no-benchmark
```

### MA 周期优化

```bash
python backtests/ma_backtest.py --symbol BTCUSDT --interval 1d --optimize --periods 5,10,20,30,50,100
```

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--symbol` | `BTCUSDT` | 交易对 |
| `--interval` | `1d` | 时间周期: `1m`, `5m`, `15m`, `1h`, `4h`, `1d` |
| `--ma-period` | `10` | 均线周期 |
| `--days` | `730` | 数据天数 |
| `--optimize` | `False` | 开启参数优化 |
| `--periods` | `5,10,20,30,50,100` | 优化时的周期列表 |
| `--no-benchmark` | `False` | 禁用 Buy&Hold 对比 |

### 数据获取

首次运行时会通过 [ccxt](https://github.com/ccxt/ccxt) 从 Binance 自动下载 K 线数据并缓存到 `data/raw/`。之后直接从本地缓存读取。

```python
# 手动下载数据
from utils.data_loader import DataLoader
from datetime import datetime, timedelta

loader = DataLoader(symbol="BTCUSDT", interval="1d")
loader.download(start=datetime(2023, 1, 1), end=datetime(2024, 12, 31))
df = loader.load()  # 从缓存读取
```

### 策略逻辑

[`strategies/momentum/ma_strategy.py`](strategies/momentum/ma_strategy.py) 提供两个函数:

- `generate_ma_signals(close, ma_period=10)` — 单均线: 上穿买入，下穿卖出
- `generate_dual_ma_signals(close, fast_period=10, slow_period=30)` — 双均线: 快线穿越慢线交易

### 输出

- 控制台打印完整绩效统计 (收益率、Sharpe、MaxDD、交易次数等)
- 图表保存至 `results/figures/`:
  - `ma_{period}_{symbol}_{interval}.png` — 权益曲线 + 回撤 + 均线图
  - `ma_optimize_{symbol}_{interval}.png` — 参数优化结果
