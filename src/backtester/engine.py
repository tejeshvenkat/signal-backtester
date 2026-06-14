"""Vectorised, lookahead-free backtest engine.

The single most important rule lives here: a signal observed at the end of
period ``t`` can only earn the return of period ``t + 1``. Concretely,

    strategy_return[t] = position[t-1] * returns[t]

i.e. positions are lagged one period before they touch returns. Transaction
costs are charged on the change in the *held* position, consistently lagged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics


@dataclass
class BacktestResult:
    """Container for backtest output series plus a metrics summary."""

    returns: pd.Series        # net per-period strategy returns
    gross_returns: pd.Series  # before transaction costs
    positions: pd.Series      # target position formed from the signal at t
    turnover: pd.Series       # |held_t - held_{t-1}|
    costs: pd.Series          # transaction cost charged per period

    @property
    def equity_curve(self) -> pd.Series:
        return (1.0 + self.returns).cumprod()

    def summary(self, periods_per_year: int = metrics.TRADING_DAYS) -> dict:
        return {
            "sharpe": metrics.sharpe_ratio(self.returns, periods_per_year),
            "cagr": metrics.cagr(self.returns, periods_per_year),
            "volatility": metrics.volatility(self.returns, periods_per_year),
            "max_drawdown": metrics.max_drawdown(self.returns),
            "avg_turnover": float(self.turnover.mean()),
            "hit_rate": metrics.hit_rate(self.returns),
            "total_cost": float(self.costs.sum()),
            "n_periods": int(len(self.returns)),
        }


def _normalize(signal: pd.Series, method: str, window: int = 60) -> pd.Series:
    """Map a raw signal to target positions.

    ``raw``, ``sign``, ``clip`` and ``rolling_zscore`` are lookahead-free.
    ``zscore`` uses full-sample statistics and is provided only for quick
    scaling -- prefer ``rolling_zscore`` for strict out-of-sample work.
    """
    if method == "raw":
        return signal
    if method == "sign":
        return np.sign(signal)
    if method == "clip":
        return signal.clip(-1.0, 1.0)
    if method == "zscore":
        sd = signal.std(ddof=0)
        if sd == 0:
            return signal * 0.0
        return (signal - signal.mean()) / sd
    if method == "rolling_zscore":
        roll_mean = signal.rolling(window).mean()
        roll_std = signal.rolling(window).std(ddof=0)
        z = (signal - roll_mean) / roll_std
        return z.replace([np.inf, -np.inf], np.nan)
    raise ValueError(f"unknown position method: {method!r}")


def run_backtest(signal, returns, cost_bps: float = 0.0,
                 position: str = "sign",
                 periods_per_year: int = metrics.TRADING_DAYS,
                 zscore_window: int = 60,
                 vol_target: float | None = None,
                 vol_window: int = 20,
                 max_leverage: float = 5.0) -> BacktestResult:
    """Backtest a single-asset signal against per-period returns.

    Parameters
    ----------
    signal, returns:
        Aligned series. ``signal[t]`` is known at the end of period ``t``;
        ``returns[t]`` is the return of period ``t``.
    cost_bps:
        Cost in basis points charged on the absolute change in held position.
    position:
        Position sizing rule -- see :func:`_normalize`.
    zscore_window:
        Window for the ``rolling_zscore`` position rule.
    vol_target:
        If set, scale positions to target this *annualised* volatility, using a
        trailing volatility estimate (lagged one period, so lookahead-free).
        Leverage is capped at ``max_leverage``.
    """
    sig = metrics._as_series(signal).reset_index(drop=True)
    rets = metrics._as_series(returns).reset_index(drop=True)
    positions = _normalize(sig, position, zscore_window).fillna(0.0)

    if vol_target is not None:
        per_period_target = vol_target / np.sqrt(periods_per_year)
        vol_est = rets.rolling(vol_window).std().shift(1)  # info up to t-1 only
        scale = (per_period_target / vol_est).replace([np.inf, -np.inf], np.nan)
        scale = scale.clip(upper=max_leverage).fillna(0.0)
        positions = positions * scale

    held = positions.shift(1).fillna(0.0)          # lookahead-free
    gross = held * rets
    trades = held.diff().abs()
    trades.iloc[0] = abs(held.iloc[0])
    costs = trades * (cost_bps * 1e-4)
    net = gross - costs

    return BacktestResult(
        returns=net,
        gross_returns=gross,
        positions=positions,
        turnover=trades,
        costs=costs,
    )


def run_cross_sectional_backtest(signals: pd.DataFrame, returns: pd.DataFrame,
                                 cost_bps: float = 0.0,
                                 periods_per_year: int = metrics.TRADING_DAYS
                                 ) -> BacktestResult:
    """Dollar-neutral long/short backtest across a cross-section of assets.

    Each period: cross-sectionally demean the signal (dollar neutral), scale to
    unit gross exposure, then earn the next period's returns. Lookahead-free:
    weights are lagged one period before meeting returns.
    """
    sig = signals.astype(float).reset_index(drop=True)
    rets = returns.astype(float).reset_index(drop=True).reindex_like(sig)

    weights = sig.sub(sig.mean(axis=1), axis=0)
    gross_exposure = weights.abs().sum(axis=1)
    weights = weights.div(gross_exposure.replace(0.0, np.nan), axis=0).fillna(0.0)

    held = weights.shift(1).fillna(0.0)
    gross = (held * rets).sum(axis=1)
    trades = held.diff().abs().sum(axis=1)
    trades.iloc[0] = held.iloc[0].abs().sum()
    costs = trades * (cost_bps * 1e-4)
    net = gross - costs

    return BacktestResult(
        returns=net,
        gross_returns=gross,
        positions=weights.abs().sum(axis=1),  # gross exposure over time (~1)
        turnover=trades,
        costs=costs,
    )
