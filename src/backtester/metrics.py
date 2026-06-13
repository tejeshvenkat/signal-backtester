"""Performance and signal-quality metrics.

Conventions used throughout the package:

* ``returns[t]`` is the simple return realised over period ``t``.
* ``signal[t]`` is known at the *end* of period ``t``; it can therefore only be
  acted on from period ``t + 1`` onward (see :mod:`backtester.engine`).

All return series are per-period; annualisation uses ``periods_per_year``
(252 for daily data).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _as_series(x) -> pd.Series:
    """Coerce array-like input to a float ``pd.Series``."""
    if isinstance(x, pd.Series):
        return x.astype(float)
    return pd.Series(np.asarray(x, dtype=float))


def sharpe_ratio(returns, periods_per_year: int = TRADING_DAYS,
                 risk_free: float = 0.0) -> float:
    """Annualised Sharpe ratio using the sample std (ddof=1).

    Returns ``nan`` for fewer than two observations or zero volatility.
    """
    r = _as_series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    excess = r - risk_free / periods_per_year
    sd = excess.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def volatility(returns, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised volatility (sample std)."""
    r = _as_series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


def information_coefficient(signal, values, method: str = "spearman") -> float:
    """Correlation between two already-aligned series.

    ``method="spearman"`` gives the rank IC (default, the quant standard);
    ``method="pearson"`` gives the linear IC. Use :func:`forward_ic` when you
    want predictive IC against *future* returns.
    """
    s = _as_series(signal).reset_index(drop=True)
    v = _as_series(values).reset_index(drop=True)
    df = pd.concat([s, v], axis=1).dropna()
    if len(df) < 2:
        return float("nan")
    if df.iloc[:, 0].nunique() < 2 or df.iloc[:, 1].nunique() < 2:
        return float("nan")
    return float(df.iloc[:, 0].corr(df.iloc[:, 1], method=method))


def forward_ic(signal, returns, horizon: int = 1,
               method: str = "spearman") -> float:
    """Predictive IC: corr(signal[t], cumulative return over t+1 .. t+horizon).

    This is the honest measure of predictive power because it aligns each
    signal with the return it could actually have earned (strictly in the
    future), never the contemporaneous one.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    s = _as_series(signal).reset_index(drop=True)
    r = _as_series(returns).reset_index(drop=True)
    fwd = sum(r.shift(-k) for k in range(1, horizon + 1))
    return information_coefficient(s, fwd, method=method)


def max_drawdown(returns) -> float:
    """Maximum peak-to-trough drawdown of the compounded equity curve.

    Non-positive (e.g. ``-0.20`` for a 20% drawdown).
    """
    r = _as_series(returns).dropna()
    if len(r) == 0:
        return float("nan")
    equity = (1.0 + r).cumprod()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def cagr(returns, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate implied by the return series."""
    r = _as_series(returns).dropna()
    if len(r) == 0:
        return float("nan")
    total_growth = float((1.0 + r).prod())
    if total_growth <= 0:
        return -1.0
    years = len(r) / periods_per_year
    return total_growth ** (1.0 / years) - 1.0


def turnover(positions) -> float:
    """Average per-period turnover = mean ``|position_t - position_{t-1}|``."""
    p = _as_series(positions)
    if len(p) < 2:
        return 0.0
    return float(p.diff().abs().mean())


def hit_rate(returns) -> float:
    """Fraction of non-flat periods with a strictly positive return."""
    r = _as_series(returns).dropna()
    nonzero = r[r != 0.0]
    if len(nonzero) == 0:
        return float("nan")
    return float((nonzero > 0).mean())
