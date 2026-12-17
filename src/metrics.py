from __future__ import annotations

import numpy as np
import pandas as pd


def performance_metrics(returns: pd.Series, annual_risk_free_rate: float = 0.02) -> dict[str, float]:
    """Calculate annualized performance metrics from monthly net returns."""
    r = returns.dropna().astype(float)
    keys = ["annualized_return", "annualized_volatility", "sharpe", "max_drawdown", "total_return"]
    if len(r) < 2:
        return {key: float("nan") for key in keys}

    annualized_return = float(r.mean() * 12)
    annualized_volatility = float(r.std(ddof=1) * np.sqrt(12))
    monthly_rf = (1 + annual_risk_free_rate) ** (1 / 12) - 1
    excess_annualized = float((r - monthly_rf).mean() * 12)
    sharpe = excess_annualized / annualized_volatility if annualized_volatility > 0 else float("nan")
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1

    return {
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()),
        "total_return": float(wealth.iloc[-1] - 1),
    }


def summarize_returns(returns: pd.DataFrame, annual_risk_free_rate: float) -> pd.DataFrame:
    rows = {name: performance_metrics(returns[name], annual_risk_free_rate) for name in returns.columns}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("portfolio")
