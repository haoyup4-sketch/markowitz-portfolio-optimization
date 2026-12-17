from __future__ import annotations

import pandas as pd
import yfinance as yf


def download_monthly_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted prices and convert them to month-end observations."""
    raw = yf.download(
        tickers=tickers, start=start, end=end, auto_adjust=True,
        progress=False, group_by="column", threads=True,
    )
    if raw.empty:
        raise RuntimeError("No market data returned. Check internet connection and ticker symbols.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" not in raw.columns.get_level_values(0):
            raise RuntimeError("Downloaded data do not contain a Close price field.")
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    prices.index = pd.to_datetime(prices.index)
    return prices.sort_index().resample("ME").last().dropna(axis=1, how="all")


def common_monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Return monthly simple returns on a common complete-case sample."""
    returns = prices.pct_change(fill_method=None)
    returns = returns.replace([float("inf"), float("-inf")], pd.NA).dropna(how="any")
    if returns.empty:
        raise ValueError("No common complete monthly return sample. Check ticker history and start date.")
    return returns.astype(float)
