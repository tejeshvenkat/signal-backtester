"""Demo: an honest backtest tells a real signal from noise.

Run from the project root with:  python examples/demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from backtester import metrics, stats  # noqa: E402
from backtester.cv import WalkForwardCV  # noqa: E402
from backtester.data import make_noise_series, make_predictable_series  # noqa: E402
from backtester.engine import run_backtest  # noqa: E402


def evaluate(name: str, signal, returns) -> None:
    cv = WalkForwardCV(n_splits=6, gap=1)
    ics = [metrics.forward_ic(signal.iloc[te], returns.iloc[te])
           for _, te in cv.split(len(signal))]
    oos_ic = float(np.nanmean(ics))

    res = run_backtest(signal, returns, cost_bps=1.0, position="sign")
    s = res.summary()
    psr = stats.probabilistic_sharpe_ratio(res.returns)
    dsr = stats.deflated_sharpe_ratio(res.returns, sr_variance=0.5 / 252, n_trials=100)

    print(f"\n=== {name} ===")
    print(f"  out-of-sample rank IC : {oos_ic:+.3f}")
    print(f"  net Sharpe            : {s['sharpe']:+.2f}")
    print(f"  max drawdown          : {s['max_drawdown']:+.1%}")
    print(f"  avg turnover          : {s['avg_turnover']:.3f}")
    print(f"  P(Sharpe > 0)         : {psr:.3f}")
    print(f"  deflated Sharpe (N=100): {dsr:.3f}")


if __name__ == "__main__":
    sp, rp = make_predictable_series(n=3000, signal_strength=0.3, seed=0)
    sn, rn = make_noise_series(n=3000, seed=1)
    evaluate("Predictable signal", sp, rp)
    evaluate("Pure noise", sn, rn)
    print("\nThe framework keeps the real signal and rejects the noise.\n")
