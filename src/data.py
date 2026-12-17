from __future__ import annotations

import time

import pandas as pd
import yfinance as yf


def download_monthly_prices(
    tickers: list[str],
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """Download ETF prices sequentially with retries and exclude partial months."""
    downloaded = {}

    for ticker in tickers:
        prices = None
        last_error = None

        for attempt in range(3):
            try:
                raw = yf.download(
                    tickers=ticker,
                    start=start,
                    end=end,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                    group_by="column",
                    timeout=30,
                )
                if raw.empty:
                    raise RuntimeError("No data returned")

                if isinstance(raw.columns, pd.MultiIndex):
                    close = None
                    for level in range(raw.columns.nlevels):
                        if "Close" in raw.columns.get_level_values(level):
                            close = raw.xs("Close", axis=1, level=level)
                            break
                    if close is None:
                        raise RuntimeError("Close price field not found")
                    if isinstance(close, pd.DataFrame):
                        series = close[ticker] if ticker in close.columns else close.iloc[:, 0]
                    else:
                        series = close
                else:
                    if "Close" not in raw.columns:
                        raise RuntimeError("Close price field not found")
                    series = raw["Close"]

                prices = pd.to_numeric(series, errors="coerce")
                prices.name = ticker
                break

            except Exception as exc:
                last_error = exc
                print(f"{ticker}: attempt {attempt + 1}/3 failed: {exc}")
                time.sleep(2 * (attempt + 1))

        if prices is None:
            raise RuntimeError(
                f"Failed to download {ticker} after 3 attempts: {last_error}"
            )

        downloaded[ticker] = prices
        print(f"Downloaded {ticker} successfully.")
        time.sleep(1)

    result = pd.DataFrame(downloaded)
    result.index = pd.to_datetime(result.index)
    result = result.sort_index().resample("ME").last()

    # A partial current month must not be labelled as a completed month-end.
    current_month = pd.Timestamp.now().to_period("M")
    result = result[result.index.to_period("M") < current_month]

    result = result.dropna(axis=1, how="all")
    missing = [ticker for ticker in tickers if ticker not in result.columns]
    if missing:
        raise RuntimeError(f"Missing tickers in downloaded data: {missing}")

    return result


def common_monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Return monthly simple returns on a common complete-case sample."""
    returns = prices.pct_change(fill_method=None)
    returns = returns.replace(
        [float("inf"), float("-inf")],
        pd.NA,
    ).dropna(how="any")
    if returns.empty:
        raise ValueError(
            "No common complete monthly return sample. "
            "Check ticker history and start date."
        )
    return returns.astype(float)
