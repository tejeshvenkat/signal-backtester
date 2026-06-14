# signal-backtester

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![tests](https://img.shields.io/badge/tests-40%20passing-brightgreen)
![deps](https://img.shields.io/badge/deps-numpy%20%2B%20pandas-orange)
![scipy-free](https://img.shields.io/badge/SciPy-not%20required-success)

**A leakage-free backtesting and signal-evaluation framework for quantitative research.**

A backtest lies in exactly two ways — it peeks at the future (*lookahead bias*),
or it is the lucky winner of hundreds of silent attempts (*multiple testing*).
This library is built to make both impossible by default, and every guarantee is
backed by a test that would fail if the guarantee broke.

---

## Highlights

- **Leakage-free cross-validation** — walk-forward and López de Prado **purged
  k-fold with embargo**; a training label can never overlap the test window.
- **Lookahead-free engine** — positions are lagged one period before they meet
  returns (`r_t = position_{t-1} · ret_t`), with costs on realised turnover,
  optional **rolling-z-score** sizing and **volatility targeting** (trailing-only).
- **Significance under selection bias** — Probabilistic & **Deflated Sharpe
  Ratio**, so "best of 200 tries" is judged against the bar pure luck would clear.
- **Real data, zero extra deps** — a stdlib Yahoo Finance adapter (no `yfinance`,
  no SciPy) plus CSV loaders; the normal CDF/PPF are implemented from scratch.

## Quickstart

```bash
python -m pip install -e ".[dev]"   # optional; tests run without install
pytest                              # 40 tests
python examples/demo.py            # tells a real signal from noise
python examples/real_data_demo.py  # momentum on real SPY + a 10-name basket
```

```python
from backtester import run_backtest, WalkForwardCV, deflated_sharpe_ratio

res = run_backtest(signal, returns, cost_bps=1.0, vol_target=0.10)
print(res.summary())                 # Sharpe, CAGR, max drawdown, turnover, ...
```

## Results

**Synthetic (known ground truth):** the framework keeps the signal, rejects the noise.

| | Predictable signal | Pure noise |
|---|---|---|
| Out-of-sample rank IC | **+0.29** | +0.00 |
| Deflated Sharpe (N=100) | **1.00** (real) | **0.00** (rejected) |

**Real SPY (15y daily, after costs)** — `examples/real_data_demo.py`:

```
momentum (sign)            Sharpe +0.23   maxDD -52%
momentum (10% vol target)  Sharpe +0.53   maxDD -29%
buy & hold SPY             Sharpe +0.87   maxDD -34%
```

Two honest lessons fall straight out: vol targeting roughly doubles the Sharpe
and halves the drawdown, and buy-and-hold still beats the timing rule. A
framework that tells you that is doing its job.

## Architecture

| Module | Responsibility |
|---|---|
| `cv.py` | `WalkForwardCV`, `PurgedKFoldCV` (purge + embargo) |
| `engine.py` | vectorised, lookahead-free backtest (single-asset & cross-sectional) |
| `metrics.py` | Sharpe, forward/rank IC, max drawdown, CAGR, turnover, hit rate |
| `stats.py` | Probabilistic & Deflated Sharpe; normal CDF/PPF from scratch (no SciPy) |
| `marketdata.py` | Yahoo Finance fetch (stdlib), CSV load/save, prices → returns |
| `data.py` | synthetic series with a *known* ground truth |

**Conventions:** `returns[t]` is the return of period `t`; `signal[t]` is known
at the *end* of `t` and can only be acted on from `t+1`.

## What the tests prove

- **No CV leakage** — purged k-fold yields zero train/test label-span overlap,
  full coverage, and correct embargo (`test_cv.py`).
- **No lookahead** — a signal at `t` earns the return at `t+1`, never `t`; costs
  strictly reduce returns; rolling z-score uses no future data (`test_engine.py`).
- **Honest statistics** — normal CDF/PPF match known values; the Deflated Sharpe
  falls as trials rise (`test_stats.py`).
- **End-to-end** — a real signal keeps a positive OOS IC and Sharpe > 1 after
  costs; the "best of 200 mined noise strategies" is judged insignificant
  (`test_integration.py`).

## Part of a four-project quant-research suite

1. [signal-backtester](https://github.com/tejeshvenkat/signal-backtester) — this repo: the rigorous evaluation core.
2. [ml-alpha-pipeline](https://github.com/tejeshvenkat/ml-alpha-pipeline) — ML signal research, built on this backtester.
3. [numerics-from-scratch](https://github.com/tejeshvenkat/numerics-from-scratch) — linear algebra / optimisation / ODE-SDE by hand.
4. [microstructure-alpha](https://github.com/tejeshvenkat/microstructure-alpha) — order-flow-imbalance prediction, evaluated here.

## References

- Bailey & López de Prado, *The Sharpe Ratio Efficient Frontier* (2012) — PSR.
- Bailey & López de Prado, *The Deflated Sharpe Ratio* (2014) — DSR.
- López de Prado, *Advances in Financial Machine Learning* (2018) — purging & embargo.
