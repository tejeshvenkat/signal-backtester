"""A leakage-free backtesting and signal-evaluation framework for quant research."""
from .cv import PurgedKFoldCV, WalkForwardCV
from .engine import BacktestResult, run_backtest, run_cross_sectional_backtest
from .marketdata import fetch_yahoo, load_csv, save_csv, to_returns
from .metrics import (
    cagr,
    forward_ic,
    hit_rate,
    information_coefficient,
    max_drawdown,
    sharpe_ratio,
    turnover,
    volatility,
)
from .stats import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    normal_cdf,
    normal_ppf,
    probabilistic_sharpe_ratio,
)

__version__ = "0.1.0"

__all__ = [
    "WalkForwardCV",
    "PurgedKFoldCV",
    "run_backtest",
    "run_cross_sectional_backtest",
    "BacktestResult",
    "fetch_yahoo",
    "load_csv",
    "save_csv",
    "to_returns",
    "sharpe_ratio",
    "volatility",
    "information_coefficient",
    "forward_ic",
    "max_drawdown",
    "cagr",
    "turnover",
    "hit_rate",
    "normal_cdf",
    "normal_ppf",
    "probabilistic_sharpe_ratio",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
]
