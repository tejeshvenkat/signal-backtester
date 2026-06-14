"""Run the backtester on real market data (cached under ../data).

Demonstrates an honest result: a naive time-series momentum rule on SPY, and a
cross-sectional momentum long/short on a 10-name basket, both after costs.

Run from the project root with:  python examples/real_data_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from backtester import stats  # noqa: E402
from backtester.engine import run_backtest, run_cross_sectional_backtest  # noqa: E402
from backtester.marketdata import load_csv, to_returns  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


def _print(name: str, res, n_trials: int = 1) -> None:
    s = res.summary()
    dsr = stats.deflated_sharpe_ratio(res.returns, sr_variance=0.5 / 252, n_trials=n_trials)
    print(f"  {name:<32} Sharpe={s['sharpe']:+5.2f}  "
          f"CAGR={s['cagr']:+6.1%}  maxDD={s['max_drawdown']:+6.1%}  DSR={dsr:.3f}")


def main() -> None:
    print("=== SPY time-series momentum (12-month, daily, after 1bp costs) ===")
    spy = load_csv(str(DATA / "spy.csv"))
    r = to_returns(spy).reset_index(drop=True)
    # signal known at end of day t: sign of trailing ~12-month return
    momentum = r.rolling(252).sum()
    res_raw = run_backtest(momentum, r, cost_bps=1.0, position="sign")
    res_vt = run_backtest(momentum, r, cost_bps=1.0, position="sign", vol_target=0.10)
    _print("momentum (sign)", res_raw)
    _print("momentum (10% vol target)", res_vt)
    _print("buy & hold SPY", run_backtest(r * 0 + 1, r, cost_bps=0.0, position="raw"))

    print("\n=== Cross-sectional momentum long/short (10-name basket) ===")
    basket = load_csv(str(DATA / "basket_close.csv"))
    rets = basket.pct_change().dropna().reset_index(drop=True)
    signal = rets.rolling(126).sum()  # 6-month momentum per name
    res_cs = run_cross_sectional_backtest(signal, rets, cost_bps=2.0)
    _print("XS momentum (dollar-neutral)", res_cs)

    print("\nNote: these are simple, honest rules on real data; weak/!significant")
    print("results (low DSR) are the expected, truthful outcome -- that is the point.")


if __name__ == "__main__":
    main()
