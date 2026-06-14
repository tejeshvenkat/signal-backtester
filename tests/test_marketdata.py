"""Tests for the market-data adapters.

These run offline: the JSON parser is exercised with a synthetic payload, and
CSV loading uses the cached real data committed under ``data/``.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtester.marketdata import _parse_chart_json, load_csv, to_returns

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_parse_chart_json_minimal():
    payload = {
        "chart": {"result": [{
            "timestamp": [1_600_000_000, 1_600_086_400],
            "indicators": {
                "quote": [{
                    "open": [10.0, 11.0], "high": [10.5, 11.5],
                    "low": [9.5, 10.5], "close": [10.2, 11.2],
                    "volume": [1000, 1100],
                }],
                "adjclose": [{"adjclose": [10.1, 11.1]}],
            },
        }]}
    }
    df = _parse_chart_json(payload)
    assert list(df.columns) == ["open", "high", "low", "close", "volume", "adj_close"]
    assert len(df) == 2
    assert df["close"].iloc[1] == pytest.approx(11.2)


def test_to_returns_basic():
    prices = pd.Series([100.0, 110.0, 99.0])
    r = to_returns(prices)
    assert r.iloc[0] == pytest.approx(0.10)
    assert r.iloc[1] == pytest.approx(-0.10)
    assert len(r) == 2  # first NaN dropped


def test_to_returns_prefers_adj_close():
    df = pd.DataFrame({"close": [100.0, 200.0], "adj_close": [100.0, 110.0]})
    r = to_returns(df)
    assert r.iloc[0] == pytest.approx(0.10)  # used adj_close, not close


@pytest.mark.skipif(not (DATA_DIR / "spy.csv").exists(), reason="cached data absent")
def test_cached_spy_loads_and_is_sane():
    prices = load_csv(str(DATA_DIR / "spy.csv"))
    assert "close" in prices.columns
    assert len(prices) > 1000
    r = to_returns(prices)
    # daily equity index returns: tiny mean, single-digit-percent daily moves
    assert abs(r.mean()) < 0.01
    assert r.std() < 0.1
    assert np.isfinite(r).all()
