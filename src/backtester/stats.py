"""Statistical significance of Sharpe ratios under multiple testing.

Implements the Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio
(DSR) of Bailey & Lopez de Prado, plus self-contained normal CDF / inverse
CDF so the package needs no SciPy.

References:
    Bailey, D. & Lopez de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
    Bailey, D. & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

EULER_MASCHERONI = 0.5772156649015329


def normal_cdf(x: float) -> float:
    """Standard normal CDF via the error function (stdlib)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normal_ppf(p: float) -> float:
    """Inverse standard normal CDF (quantile function).

    Acklam's rational approximation refined with one Halley step; accurate to
    full double precision on the open interval (0, 1).
    """
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf

    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = ((((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
             / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0))
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
             / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0))
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -((((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
              / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0))

    # One Halley refinement step for full precision.
    e = normal_cdf(x) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
    return x - u / (1.0 + x * u / 2.0)


def _sharpe_and_moments(returns):
    """Return (n, per-period SR, skewness, kurtosis) for a return series.

    SR uses the sample std (ddof=1); skewness and kurtosis are the standardised
    population moments (kurtosis = 3 for a normal distribution).
    """
    r = np.asarray(_drop_na(returns), dtype=float)
    n = len(r)
    if n < 3:
        return n, float("nan"), float("nan"), float("nan")
    mean = r.mean()
    sd_sample = r.std(ddof=1)
    if sd_sample == 0:
        return n, float("nan"), float("nan"), float("nan")
    sr = mean / sd_sample
    m2 = np.mean((r - mean) ** 2)
    m3 = np.mean((r - mean) ** 3)
    m4 = np.mean((r - mean) ** 4)
    skew = m3 / m2 ** 1.5
    kurt = m4 / m2 ** 2
    return n, sr, skew, kurt


def _drop_na(returns):
    return pd.Series(returns).dropna().to_numpy()


def probabilistic_sharpe_ratio(returns, benchmark_sr: float = 0.0) -> float:
    """P(true per-period Sharpe > ``benchmark_sr``) given the observed sample.

    Accounts for sample length, skewness and kurtosis. ``benchmark_sr`` is a
    *per-period* (non-annualised) Sharpe ratio.
    """
    n, sr, skew, kurt = _sharpe_and_moments(returns)
    if not np.isfinite(sr):
        return float("nan")
    var = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    denom = math.sqrt(max(var, 1e-12))
    stat = (sr - benchmark_sr) * math.sqrt(n - 1) / denom
    return normal_cdf(stat)


def expected_max_sharpe(sr_variance: float, n_trials: int) -> float:
    """Expected maximum of ``n_trials`` independent Sharpe estimates.

    Extreme-value (Gumbel) approximation from the Deflated Sharpe Ratio paper.
    ``sr_variance`` is the variance of the per-period Sharpe ratios across the
    trials. Returns 0 for a single trial (no selection bias).
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    gamma = EULER_MASCHERONI
    z1 = normal_ppf(1.0 - 1.0 / n_trials)
    z2 = normal_ppf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(sr_variance) * ((1.0 - gamma) * z1 + gamma * z2)


def deflated_sharpe_ratio(returns, sr_variance: float, n_trials: int) -> float:
    """Deflated Sharpe Ratio: PSR against the Sharpe expected from luck alone.

    The benchmark is the expected maximum Sharpe across ``n_trials``
    configurations, so a strategy selected as "best" out of many is judged
    against the bar that pure noise would have cleared. Higher ``n_trials``
    deflates the result.
    """
    sr0 = expected_max_sharpe(sr_variance, n_trials)
    return probabilistic_sharpe_ratio(returns, benchmark_sr=sr0)
