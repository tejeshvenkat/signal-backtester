# signal-backtester

A small, dependency-light **backtesting and signal-evaluation framework** built
around one principle that separates research from wishful thinking: *don't fool
yourself*. Every component is designed to stop the two ways a backtest lies —
**lookahead bias** and **multiple testing** — and there is a test that proves
each guarantee.

## Why it exists

A backtest that looks great in-sample is worthless if it leaked future
information or was cherry-picked from hundreds of tries. This library makes the
honest path the default:

- **Leakage-free cross-validation** — walk-forward and purged k-fold with
  embargo, so a training label can never overlap the test window.
- **A lookahead-free engine** — positions are lagged one period before they
  touch returns, with transaction costs charged on realised turnover. Optional
  **rolling-z-score** sizing and **volatility targeting** (both trailing-only).
- **Statistical significance under selection bias** — Probabilistic and
  Deflated Sharpe Ratios, so "best of 200 tries" is judged against the bar that
  pure luck would clear.
- **Real market data, zero extra deps** — a stdlib Yahoo Finance adapter plus
  CSV loaders; cached prices under `data/` keep results reproducible offline.

## Install / run

```bash
python -m pip install -e ".[dev]"   # optional; tests also run without install
pytest                              # run the full suite
python examples/demo.py            # see it tell signal from noise
python examples/real_data_demo.py  # momentum on real SPY + a 10-name basket
```

### On real data

`real_data_demo.py` runs simple, honest rules on cached real prices. A
representative run (after costs):

```
=== SPY time-series momentum (12-month, daily, after 1bp costs) ===
  momentum (sign)              Sharpe=+0.23  CAGR= +2.4%  maxDD=-51.7%  DSR=0.81
  momentum (10% vol target)    Sharpe=+0.53  CAGR= +5.5%  maxDD=-28.7%  DSR=0.98
  buy & hold SPY               Sharpe=+0.87  CAGR=+14.4%  maxDD=-33.7%  DSR=1.00
```

Two honest lessons fall straight out: volatility targeting roughly doubles the
momentum rule's Sharpe and halves its drawdown, and plain buy-and-hold still
beats the timing rule. A framework that tells you that is doing its job.

`demo.py` prints something like:

```
=== Predictable signal ===
  out-of-sample rank IC : +0.27
  net Sharpe            : +4.x
  ...
=== Pure noise ===
  out-of-sample rank IC : +0.00
  net Sharpe            : ~0
```

## Layout

| Module | What it does |
|---|---|
| `cv.py` | `WalkForwardCV`, `PurgedKFoldCV` (purge + embargo) |
| `engine.py` | vectorised, lookahead-free backtest (single-asset & cross-sectional) |
| `metrics.py` | Sharpe, forward/rank IC, max drawdown, CAGR, turnover, hit rate |
| `stats.py` | Probabilistic & Deflated Sharpe Ratio; self-contained normal CDF/PPF (no SciPy) |
| `marketdata.py` | Yahoo Finance fetch (stdlib only), CSV load/save, prices → returns |
| `data.py` | synthetic series with a *known* ground truth |

## Conventions

- `returns[t]` is the return of period `t`; `signal[t]` is known at the **end**
  of period `t` and can only be acted on from `t + 1`.
- The engine enforces this as `strategy_return[t] = position[t-1] * returns[t]`.

## What the tests prove

- `test_cv.py` — purged k-fold produces **no** train/test label-span overlap
  (the leakage-free property), plus full coverage and embargo enforcement.
- `test_engine.py` — a signal at `t` earns the return at `t+1`, never `t`;
  costs strictly reduce returns.
- `test_stats.py` — normal CDF/PPF match known values; the Deflated Sharpe
  Ratio falls as the number of trials rises.
- `test_integration.py` — a real signal keeps a positive out-of-sample IC and a
  Sharpe above 1 after costs; pure noise shows no edge, and the "best of 200
  mined noise strategies" is correctly judged insignificant.

## References

- Bailey & López de Prado, *The Sharpe Ratio Efficient Frontier* (2012) — PSR.
- Bailey & López de Prado, *The Deflated Sharpe Ratio* (2014) — DSR.
- López de Prado, *Advances in Financial Machine Learning* (2018) — purging & embargo.
