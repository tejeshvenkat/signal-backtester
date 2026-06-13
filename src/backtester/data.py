"""Synthetic data with a *known* ground truth, for demos and tests.

The whole point of the framework is to tell a real signal from noise, so the
generators come in two flavours: one where the signal genuinely predicts the
next return, and one where it does not.

Convention (matches the engine): ``returns[t] = strength * signal[t-1] + noise``
so that ``signal[t]`` predicts ``returns[t+1]``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_predictable_series(n: int = 2000, signal_strength: float = 0.3,
                            seed: int = 0) -> tuple[pd.Series, pd.Series]:
    """A signal that genuinely predicts next-period returns.

    Returns ``(signal, returns)``. The theoretical Pearson IC between the signal
    and the next return is ``strength / sqrt(strength**2 + 1)``.
    """
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(n)
    noise = rng.standard_normal(n)
    returns = np.empty(n)
    returns[0] = noise[0]
    returns[1:] = signal_strength * signal[:-1] + noise[1:]
    returns *= 0.01  # ~1% per-period vol
    idx = pd.RangeIndex(n)
    return (pd.Series(signal, index=idx, name="signal"),
            pd.Series(returns, index=idx, name="returns"))


def make_noise_series(n: int = 2000, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    """A signal with no predictive power (independent of returns)."""
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(n)
    returns = rng.standard_normal(n) * 0.01
    idx = pd.RangeIndex(n)
    return (pd.Series(signal, index=idx, name="signal"),
            pd.Series(returns, index=idx, name="returns"))


def make_cross_section(n_periods: int = 500, n_assets: int = 20,
                       signal_strength: float = 0.2,
                       seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A predictable cross-section: ``signal[t, a]`` predicts ``returns[t+1, a]``."""
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal((n_periods, n_assets))
    noise = rng.standard_normal((n_periods, n_assets))
    returns = np.empty_like(signal)
    returns[0] = noise[0]
    returns[1:] = signal_strength * signal[:-1] + noise[1:]
    returns *= 0.01
    cols = [f"a{i}" for i in range(n_assets)]
    return (pd.DataFrame(signal, columns=cols),
            pd.DataFrame(returns, columns=cols))
