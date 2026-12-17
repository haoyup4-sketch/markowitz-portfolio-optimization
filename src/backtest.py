from __future__ import annotations

import numpy as np
import pandas as pd

from .optimization import minimum_variance_weights, maximum_sharpe_weights


PORTFOLIOS = [
    "Equal Weight",
    "Minimum Variance",
    "Maximum Sharpe",
    "Constrained Min Variance",
    "Constrained Max Sharpe",
]


def run_walk_forward_backtest(
    asset_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    lookback_months: int = 36,
    transaction_cost_bps: float = 10.0,
    annual_risk_free_rate: float = 0.02,
    constrained_max_weight: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate weights using only prior months; apply them to the next month."""
    if lookback_months < 12:
        raise ValueError("Use at least 12 months for the estimation window.")
    if transaction_cost_bps < 0:
        raise ValueError("Transaction costs cannot be negative.")

    data = asset_returns.join(benchmark_returns.rename("SPY"), how="inner").dropna()
    assets = list(asset_returns.columns)
    if len(data) <= lookback_months:
        raise ValueError("Not enough monthly observations for the chosen lookback window.")
    if not 1.0 / len(assets) <= constrained_max_weight <= 1.0:
        raise ValueError("constrained_max_weight must be feasible for the asset universe.")

    cost_rate = transaction_cost_bps / 10000
    monthly_rf = (1 + annual_risk_free_rate) ** (1 / 12) - 1
    strategy_returns = {name: [] for name in PORTFOLIOS}
    strategy_returns["SPY"] = []
    dates = []
    weight_records = []
    previous_actual = {
        name: np.full(len(assets), 1 / len(assets)) for name in PORTFOLIOS
    }

    for t in range(lookback_months, len(data)):
        train = data[assets].iloc[t - lookback_months:t]
        realized = data[assets].iloc[t].to_numpy(dtype=float)
        mu = train.mean().to_numpy(dtype=float)
        cov = train.cov().to_numpy(dtype=float)
        targets = {
            "Equal Weight": np.full(len(assets), 1 / len(assets)),
            "Minimum Variance": minimum_variance_weights(mu, cov),
            "Maximum Sharpe": maximum_sharpe_weights(mu, cov, monthly_rf),
            "Constrained Min Variance": minimum_variance_weights(
                mu, cov, max_weight=constrained_max_weight
            ),
            "Constrained Max Sharpe": maximum_sharpe_weights(
                mu, cov, monthly_rf, max_weight=constrained_max_weight
            ),
        }

        dates.append(data.index[t])
        for name, target in targets.items():
            old = previous_actual[name]
            turnover = 0.5 * float(np.abs(target - old).sum())
            transaction_cost = turnover * cost_rate
            gross_return = float(target @ realized)
            strategy_returns[name].append(
                (1 + gross_return) * (1 - transaction_cost) - 1
            )

            denominator = 1 + gross_return
            previous_actual[name] = (
                target * (1 + realized) / denominator
                if denominator > 0 else target.copy()
            )
            row = {"date": data.index[t], "portfolio": name, "turnover": turnover}
            row.update({asset: float(weight) for asset, weight in zip(assets, target)})
            weight_records.append(row)

        strategy_returns["SPY"].append(float(data["SPY"].iloc[t]))

    result = pd.DataFrame(strategy_returns, index=pd.DatetimeIndex(dates))
    result.index.name = "date"
    return result, pd.DataFrame(weight_records)
