import numpy as np
import pandas as pd
import pytest

from backtester import metrics


def test_sharpe_matches_manual():
    r = pd.Series([0.01, -0.005, 0.02, 0.0, 0.015])
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert metrics.sharpe_ratio(r) == pytest.approx(expected)


def test_sharpe_zero_vol_is_nan():
    assert np.isnan(metrics.sharpe_ratio(pd.Series([0.01, 0.01, 0.01])))


def test_sharpe_too_short_is_nan():
    assert np.isnan(metrics.sharpe_ratio([0.01]))


def test_ic_perfect_and_inverse():
    s = pd.Series(np.arange(100, dtype=float))
    assert metrics.information_coefficient(s, s) == pytest.approx(1.0)
    assert metrics.information_coefficient(s, -s) == pytest.approx(-1.0)


def test_ic_noise_near_zero():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.standard_normal(5000))
    v = pd.Series(rng.standard_normal(5000))
    assert abs(metrics.information_coefficient(s, v)) < 0.05


def test_forward_ic_aligns_to_future():
    # returns[t] = signal[t-1]: the signal perfectly predicts the NEXT return,
    # but is (anti-)correlated contemporaneously -- forward_ic must see through this.
    signal = pd.Series([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    returns = signal.shift(1).fillna(0.0)
    assert metrics.forward_ic(signal, returns, horizon=1) == pytest.approx(1.0)
    # contemporaneous correlation is the wrong (here, negative) measure
    assert metrics.information_coefficient(signal, returns) < 1.0


def test_max_drawdown_known_path():
    # equity: 1 -> 2 -> 1  => 50% drawdown
    assert metrics.max_drawdown(pd.Series([1.0, -0.5])) == pytest.approx(-0.5)


def test_max_drawdown_monotonic_up_is_zero():
    assert metrics.max_drawdown(pd.Series([0.01, 0.01, 0.01])) == pytest.approx(0.0)


def test_turnover_and_hit_rate():
    pos = pd.Series([0.0, 1.0, -1.0, -1.0])  # |diff| = 1, 2, 0 -> mean 1.0
    assert metrics.turnover(pos) == pytest.approx(1.0)
    r = pd.Series([0.01, -0.01, 0.0, 0.02])  # 2 of 3 non-flat are positive
    assert metrics.hit_rate(r) == pytest.approx(2 / 3)


def test_cagr_doubling_in_one_year():
    r = pd.Series([1.0] + [0.0] * 251)  # +100% once, flat otherwise, 252 periods
    assert metrics.cagr(r) == pytest.approx(1.0, abs=1e-9)
