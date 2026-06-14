"""Real market-data adapters.

Fetches daily prices from Yahoo Finance's public chart endpoint using only the
standard library (no extra dependencies), reads/writes CSV, and converts prices
to returns. Fetched data should be cached to CSV so research is reproducible
offline.
"""
from __future__ import annotations

import json
import urllib.request

import pandas as pd

_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_USER_AGENT = "Mozilla/5.0 (compatible; signal-backtester/0.2)"


def _parse_chart_json(data: dict) -> pd.DataFrame:
    """Turn a Yahoo chart-API JSON payload into an OHLCV DataFrame."""
    result = data["chart"]["result"][0]
    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    frame = {
        "date": pd.to_datetime(timestamps, unit="s").normalize(),
        "open": quote.get("open"),
        "high": quote.get("high"),
        "low": quote.get("low"),
        "close": quote.get("close"),
        "volume": quote.get("volume"),
    }
    adj = result["indicators"].get("adjclose")
    if adj:
        frame["adj_close"] = adj[0].get("adjclose")
    df = pd.DataFrame(frame).dropna(subset=["close"]).set_index("date")
    df.index.name = "date"
    return df


def fetch_yahoo(symbol: str, period: str = "10y", interval: str = "1d",
                timeout: int = 30) -> pd.DataFrame:
    """Download daily OHLCV for ``symbol`` from Yahoo Finance.

    ``period`` is a Yahoo range string (e.g. ``"1y"``, ``"5y"``, ``"10y"``,
    ``"max"``). Returns a DataFrame indexed by date.
    """
    url = _CHART_URL.format(symbol=symbol) + f"?range={period}&interval={interval}"
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (trusted host)
        payload = json.load(resp)
    return _parse_chart_json(payload)


def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path)


def load_csv(path: str, date_col: str = "date") -> pd.DataFrame:
    """Load a price CSV, lower-casing columns and parsing the date index."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col)
    return df


def to_returns(prices, column: str | None = None) -> pd.Series:
    """Simple returns from a price series or an OHLCV DataFrame.

    For a DataFrame, uses ``adj_close`` if present, else ``close`` (or the named
    ``column``).
    """
    if isinstance(prices, pd.DataFrame):
        col = column or ("adj_close" if "adj_close" in prices.columns else "close")
        series = prices[col]
    else:
        series = pd.Series(prices)
    return series.astype(float).pct_change().dropna().rename("returns")
