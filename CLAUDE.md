# signal-backtester — project guide

A leakage-free backtesting and signal-evaluation framework for quant research.

## Commands
- Run tests: `pytest`
- Run the demo: `python examples/demo.py`
- (Optional) install: `python -m pip install -e ".[dev]"`

Tests import the package via `pythonpath = ["src"]` in `pyproject.toml`, so no
install is required to run them.

## Stack
- Python 3.10+, numpy, pandas. **No SciPy** — the normal CDF/PPF are implemented
  in `stats.py` on purpose; keep it that way.

## Non-negotiable correctness rules (this is the whole point of the project)
- **No lookahead.** A signal known at end of period `t` may only earn
  `returns[t+1]`. The engine enforces this via `position.shift(1)`; never remove
  the lag. Position normalisations must not use future data (full-sample
  `zscore` is flagged as such — prefer rolling/expanding for OOS work).
- **No leakage in CV.** Any new splitter must guarantee train/test label spans
  do not overlap. There is a property test for this — keep it green.
- **Honesty over flattery.** Report out-of-sample metrics; when evaluating a
  selected strategy, deflate the Sharpe by the number of trials.

## Conventions
- `returns[t]` = return of period `t`; `signal[t]` known at end of `t`.
- Every rigor claim must have a test that would fail if the claim broke.

## Style
- Type hints, concise docstrings, `from __future__ import annotations`.
- Match the existing module structure; prefer vectorised pandas/numpy.
