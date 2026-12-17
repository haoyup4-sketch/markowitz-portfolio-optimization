from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from .data import download_monthly_prices, common_monthly_returns
from .backtest import run_walk_forward_backtest
from .metrics import summarize_returns
from .concentration import calculate_concentration, summarize_concentration


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    config = json.loads((ROOT / "config.json").read_text())
    RESULTS.mkdir(exist_ok=True)
    tickers = config["assets"] + [config["benchmark"]]
    prices = download_monthly_prices(tickers, config["start_date"], config["end_date"])
    missing = sorted(set(tickers) - set(prices.columns))
    if missing:
        raise RuntimeError(f"Missing tickers: {missing}")

    returns = common_monthly_returns(prices)
    monthly, weights = run_walk_forward_backtest(
        returns[config["assets"]],
        returns[config["benchmark"]],
        lookback_months=config["lookback_months"],
        transaction_cost_bps=config["transaction_cost_bps"],
        annual_risk_free_rate=config["annual_risk_free_rate"],
        constrained_max_weight=config["constrained_max_weight"],
    )
    summary = summarize_returns(monthly, config["annual_risk_free_rate"])
    monthly.to_csv(RESULTS / "monthly_returns.csv")
    summary.to_csv(RESULTS / "summary_metrics.csv")
    weights.to_csv(RESULTS / "portfolio_weights.csv", index=False)

    concentration = calculate_concentration(weights)
    concentration_summary = summarize_concentration(concentration)
    concentration.to_csv(RESULTS / "concentration_monthly.csv", index=False)
    concentration_summary.to_csv(RESULTS / "concentration_summary.csv")

    _plot_growth(monthly)
    _plot_rolling_volatility(monthly)
    _plot_weights(weights, config["assets"])
    _plot_concentration(concentration)

    print("\nOut-of-sample performance:")
    display = summary.copy()
    for col in ["annualized_return", "annualized_volatility", "max_drawdown", "total_return"]:
        display[col] = display[col].map(lambda value: f"{value:.2%}")
    display["sharpe"] = display["sharpe"].map(lambda value: f"{value:.3f}")
    print(display.to_string())
    print(f"\nBacktest period: {monthly.index.min().date()} to {monthly.index.max().date()}")
    print(f"Months tested: {len(monthly)}")
    print(f"Transaction cost: {config['transaction_cost_bps']} bps per one-way turnover")
    print(f"Constrained single-asset weight cap: {config['constrained_max_weight']:.0%}")


def _plot_growth(returns):
    ax = (1 + returns).cumprod().plot(figsize=(12, 6), linewidth=1.7)
    ax.set_title("Out-of-Sample Growth of $1")
    ax.set_ylabel("Portfolio value ($)")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(RESULTS / "cumulative_growth.png", dpi=180)
    plt.close()


def _plot_rolling_volatility(returns):
    ax = (returns.rolling(12).std() * (12 ** 0.5)).plot(figsize=(12, 6), linewidth=1.5)
    ax.set_title("Trailing 12-Month Annualized Volatility")
    ax.set_ylabel("Annualized volatility")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(RESULTS / "rolling_volatility.png", dpi=180)
    plt.close()



def _plot_concentration(concentration):
    for metric, title, ylabel, filename in [
        ("hhi", "Portfolio Concentration (Herfindahl-Hirschman Index)", "HHI", "concentration_hhi.png"),
        ("effective_number_of_assets", "Effective Number of Assets", "Effective assets", "effective_number_of_assets.png"),
    ]:
        pivot = concentration.pivot(index="date", columns="portfolio", values=metric)
        ax = pivot.plot(figsize=(12, 6), linewidth=1.6)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Date")
        ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(RESULTS / filename, dpi=180)
        plt.close()

def _plot_weights(weights, assets):
    portfolios = [
        "Minimum Variance",
        "Maximum Sharpe",
        "Constrained Min Variance",
        "Constrained Max Sharpe",
    ]
    for portfolio in portfolios:
        subset = weights[weights["portfolio"] == portfolio].set_index("date")
        ax = subset[assets].plot.area(
            figsize=(12, 6), linewidth=0, colormap="tab20"
        )
        ax.set_title(f"Monthly Target Weights: {portfolio}")
        ax.set_ylabel("Portfolio weight")
        ax.set_xlabel("Date")
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
        ax.grid(alpha=0.2)
        plt.tight_layout()
        filename = portfolio.lower().replace(" ", "_") + "_weights.png"
        plt.savefig(RESULTS / filename, dpi=180)
        plt.close()


if __name__ == "__main__":
    main()
