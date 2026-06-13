import numpy as np
import pandas as pd
import pytest

from backtester import stats


def test_normal_cdf_known_values():
    assert stats.normal_cdf(0.0) == pytest.approx(0.5)
    assert stats.normal_cdf(1.959963985) == pytest.approx(0.975, abs=1e-6)
    assert stats.normal_cdf(-1.959963985) == pytest.approx(0.025, abs=1e-6)


def test_normal_ppf_known_values():
    assert stats.normal_ppf(0.5) == pytest.approx(0.0, abs=1e-9)
    assert stats.normal_ppf(0.975) == pytest.approx(1.959963985, abs=1e-6)


def test_ppf_cdf_roundtrip():
    for x in [-3.0, -1.5, -0.3, 0.7, 1.5, 2.5]:
        assert stats.normal_ppf(stats.normal_cdf(x)) == pytest.approx(x, abs=1e-7)


def test_psr_zero_sharpe_is_half():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.standard_normal(2000) * 0.01)
    r = r - r.mean()  # force per-period Sharpe exactly 0
    assert stats.probabilistic_sharpe_ratio(r) == pytest.approx(0.5, abs=1e-6)


def test_psr_strong_positive_is_near_one():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.standard_normal(2000) * 0.01 + 0.005)  # SR ~ 0.5/period
    assert stats.probabilistic_sharpe_ratio(r) > 0.99


def test_expected_max_sharpe_increases_with_trials():
    v = 0.0025
    assert (stats.expected_max_sharpe(v, 10)
            < stats.expected_max_sharpe(v, 100)
            < stats.expected_max_sharpe(v, 1000))


def test_expected_max_sharpe_single_trial_is_zero():
    assert stats.expected_max_sharpe(0.5, 1) == 0.0


def test_dsr_decreases_with_more_trials():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.standard_normal(2000) * 0.01 + 0.0012)  # SR ~ 0.12/period
    v = 0.0025
    dsr_10 = stats.deflated_sharpe_ratio(r, sr_variance=v, n_trials=10)
    dsr_100 = stats.deflated_sharpe_ratio(r, sr_variance=v, n_trials=100)
    dsr_1000 = stats.deflated_sharpe_ratio(r, sr_variance=v, n_trials=1000)
    assert dsr_10 > dsr_100 > dsr_1000
    # all are valid probabilities
    for d in (dsr_10, dsr_100, dsr_1000):
        assert 0.0 <= d <= 1.0
