import numpy as np
import pandas as pd
import pytest

from backtester import metrics
from backtester.data import make_cross_section
from backtester.engine import run_backtest, run_cross_sectional_backtest


def test_no_lookahead_position_is_lagged():
    # A signal spike at t=2 must earn the return at t=3, never at t=2.
    signal = pd.Series([0.0, 0.0, 1.0, 0.0, 0.0])
    returns = pd.Series([0.10, 0.10, 0.10, 0.10, 0.10])
    res = run_backtest(signal, returns, cost_bps=0.0, position="sign")
    g = res.gross_returns.to_numpy()
    assert g[3] == pytest.approx(0.10)
    assert np.allclose(np.delete(g, 3), 0.0)


def test_costs_reduce_returns():
    rng = np.random.default_rng(0)
    signal = pd.Series(rng.standard_normal(500))
    returns = pd.Series(rng.standard_normal(500) * 0.01)
    free = run_backtest(signal, returns, cost_bps=0.0, position="sign")
    costly = run_backtest(signal, returns, cost_bps=10.0, position="sign")
    assert costly.costs.sum() > 0
    assert costly.returns.sum() < free.returns.sum()
    assert (costly.returns <= costly.gross_returns + 1e-12).all()  # net <= gross


def test_zero_signal_zero_pnl():
    signal = pd.Series(np.zeros(50))
    returns = pd.Series(np.random.default_rng(0).standard_normal(50) * 0.01)
    res = run_backtest(signal, returns, position="raw")
    assert res.returns.abs().sum() == pytest.approx(0.0)


def test_summary_has_expected_keys():
    rng = np.random.default_rng(0)
    signal = pd.Series(rng.standard_normal(300))
    returns = pd.Series(rng.standard_normal(300) * 0.01)
    summary = run_backtest(signal, returns, cost_bps=1.0).summary()
    for key in ["sharpe", "cagr", "volatility", "max_drawdown",
                "avg_turnover", "hit_rate", "total_cost", "n_periods"]:
        assert key in summary
    assert summary["n_periods"] == 300


def test_equity_curve_consistent():
    rng = np.random.default_rng(2)
    signal = pd.Series(rng.standard_normal(200))
    returns = pd.Series(rng.standard_normal(200) * 0.01)
    res = run_backtest(signal, returns)
    expected_final = float((1.0 + res.returns).prod())
    assert res.equity_curve.iloc[-1] == pytest.approx(expected_final)


def test_rolling_zscore_has_no_lookahead():
    rng = np.random.default_rng(0)
    signal = pd.Series(rng.standard_normal(100))
    returns = pd.Series(rng.standard_normal(100) * 0.01)
    res1 = run_backtest(signal, returns, position="rolling_zscore", zscore_window=20)
    bumped = signal.copy()
    bumped.iloc[80] += 100.0  # perturb a future signal value
    res2 = run_backtest(bumped, returns, position="rolling_zscore", zscore_window=20)
    # positions strictly before the perturbation are unchanged
    assert np.allclose(res1.positions.iloc[:80], res2.positions.iloc[:80])


def test_vol_target_controls_realized_risk():
    rng = np.random.default_rng(0)
    signal = pd.Series(rng.standard_normal(3000))
    returns = pd.Series(rng.standard_normal(3000) * 0.01)
    res = run_backtest(signal, returns, position="sign",
                       vol_target=0.10, vol_window=20)
    realized = metrics.volatility(res.returns)  # annualised
    assert 0.05 < realized < 0.20  # in the neighbourhood of the 10% target


def test_cross_sectional_runs_and_is_finite():
    sig, ret = make_cross_section(n_periods=200, n_assets=10,
                                  signal_strength=0.3, seed=0)
    res = run_cross_sectional_backtest(sig, ret, cost_bps=1.0)
    assert len(res.returns) > 0
    assert np.isfinite(res.summary()["sharpe"])
    # dollar-neutral: gross exposure is ~1 each period once positions are set
    assert res.positions.iloc[1:].between(0.99, 1.01).all()
