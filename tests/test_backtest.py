import numpy as np
import pandas as pd

from src.backtest import run_walk_forward_backtest


def sample_returns(periods: int = 18):
    dates = pd.date_range("2020-01-31", periods=periods, freq="ME")
    t = np.arange(periods, dtype=float)
    assets = pd.DataFrame(
        {
            "Asset_A": 0.004 + 0.012 * np.sin(t * 0.7),
            "Asset_B": 0.006 + 0.009 * np.cos(t * 0.5),
        },
        index=dates,
    )
    benchmark = pd.Series(
        0.007 + 0.01 * np.sin(t * 0.4 + 0.2),
        index=dates,
        name="SPY",
    )
    return assets, benchmark


def run(assets, benchmark, transaction_cost_bps=0):
    return run_walk_forward_backtest(
        assets,
        benchmark,
        lookback_months=12,
        transaction_cost_bps=transaction_cost_bps,
        annual_risk_free_rate=0.02,
        constrained_max_weight=0.60,
    )


def test_backtest_uses_only_prior_months_for_first_target_weights():
    assets, benchmark = sample_returns()
    _, original_weights = run(assets, benchmark)

    changed_assets = assets.copy()
    changed_assets.iloc[12:, :] = changed_assets.iloc[12:, :] + 0.05
    _, changed_weights = run(changed_assets, benchmark)

    original_first = original_weights[original_weights["date"] == assets.index[12]]
    changed_first = changed_weights[changed_weights["date"] == assets.index[12]]
    columns = ["Asset_A", "Asset_B"]

    np.testing.assert_allclose(
        original_first[columns].to_numpy(),
        changed_first[columns].to_numpy(),
        atol=1e-8,
    )


def test_transaction_costs_do_not_increase_strategy_net_returns():
    assets, benchmark = sample_returns()
    no_cost, _ = run(assets, benchmark, transaction_cost_bps=0)
    with_cost, _ = run(assets, benchmark, transaction_cost_bps=10)

    strategy_columns = [
        "Equal Weight",
        "Minimum Variance",
        "Maximum Sharpe",
        "Constrained Min Variance",
        "Constrained Max Sharpe",
    ]
    assert (with_cost[strategy_columns] <= no_cost[strategy_columns] + 1e-12).all().all()
    np.testing.assert_allclose(with_cost["SPY"], no_cost["SPY"])


def test_backtest_weights_are_fully_invested_and_respect_long_only_cap():
    assets, benchmark = sample_returns()
    _, weights = run(assets, benchmark)

    columns = ["Asset_A", "Asset_B"]
    assert np.all(weights[columns].to_numpy() >= -1e-8)
    np.testing.assert_allclose(weights[columns].sum(axis=1), 1.0, atol=1e-7)

    constrained = weights[
        weights["portfolio"].isin(
            ["Constrained Min Variance", "Constrained Max Sharpe"]
        )
    ]
    assert np.all(constrained[columns].to_numpy() <= 0.60 + 1e-6)
