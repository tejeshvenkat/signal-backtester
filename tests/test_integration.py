"""End-to-end: the framework must keep a real signal and reject pure noise."""
import numpy as np

from backtester import metrics, stats
from backtester.cv import WalkForwardCV
from backtester.data import make_noise_series, make_predictable_series
from backtester.engine import run_backtest


def _oos_ic(signal, returns, cv):
    ics = [metrics.forward_ic(signal.iloc[test], returns.iloc[test])
           for _, test in cv.split(len(signal))]
    return float(np.nanmean(ics))


def test_predictable_signal_has_positive_oos_ic():
    signal, returns = make_predictable_series(n=3000, signal_strength=0.3, seed=0)
    ic = _oos_ic(signal, returns, WalkForwardCV(n_splits=6, gap=1))
    assert ic > 0.1  # the real edge survives out of sample


def test_noise_signal_has_no_oos_edge():
    signal, returns = make_noise_series(n=3000, seed=1)
    ic = _oos_ic(signal, returns, WalkForwardCV(n_splits=6, gap=1))
    assert abs(ic) < 0.06  # nothing there, and the framework says so


def test_predictable_beats_noise_on_net_sharpe():
    sig_p, ret_p = make_predictable_series(n=3000, signal_strength=0.3, seed=0)
    sig_n, ret_n = make_noise_series(n=3000, seed=1)
    sharpe_p = run_backtest(sig_p, ret_p, cost_bps=1.0, position="sign").summary()["sharpe"]
    sharpe_n = run_backtest(sig_n, ret_n, cost_bps=1.0, position="sign").summary()["sharpe"]
    assert sharpe_p > sharpe_n
    assert sharpe_p > 1.0  # a genuine signal clears a real bar after costs


def test_deflated_sharpe_punishes_noise_mining():
    # Mine many noise signals, keep the best in-sample Sharpe, then ask the DSR
    # whether it is real. It should not be.
    best_returns, best_sharpe = None, -np.inf
    sharpes = []
    n_trials = 200
    for seed in range(n_trials):
        sig, ret = make_noise_series(n=1500, seed=1000 + seed)
        res = run_backtest(sig, ret, cost_bps=0.0, position="sign")
        sr = metrics.sharpe_ratio(res.returns)
        sharpes.append(sr / np.sqrt(metrics.TRADING_DAYS))  # per-period SR
        if sr > best_sharpe:
            best_sharpe, best_returns = sr, res.returns
    sr_var = float(np.var(sharpes, ddof=1))
    dsr = stats.deflated_sharpe_ratio(best_returns, sr_variance=sr_var, n_trials=n_trials)
    assert dsr < 0.95  # the "best of 200 noise strategies" is not significant
