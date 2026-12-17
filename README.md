# Does Markowitz Portfolio Optimization Actually Work?

An out-of-sample comparison of mean-variance optimization, equal-weight investing, and a broad-market benchmark.

This project evaluates whether Markowitz portfolios improve risk-adjusted performance when compared with equal-weight investing and SPY in a monthly walk-forward backtest with transaction costs.

## Research questions

1. Does unconstrained mean-variance optimization outperform an equal-weight portfolio out of sample?
2. Does a 20% single-asset weight cap reduce concentration and improve out-of-sample risk-adjusted performance?
3. How do the strategies compare with SPY after estimated transaction costs?

## Methods

- 15 diversified ETFs; SPY is a separate benchmark.
- Monthly adjusted prices downloaded with yfinance.
- Rolling 36-month estimation window.
- Long-only, fully invested minimum-variance and maximum-Sharpe portfolios.
- A constrained experiment adds a 20% maximum weight per asset while keeping the same universe and estimation window.
- Monthly walk-forward rebalancing; transaction costs based on one-way turnover.
- Annualized arithmetic return, annualized volatility, Sharpe ratio, maximum drawdown, and total return.

## Portfolio variants

| Portfolio | Construction |
|---|---|
| Equal Weight | Equal allocation across all 15 ETFs |
| Minimum Variance | Long-only global minimum variance; 100% per-asset upper bound |
| Maximum Sharpe | Long-only maximum estimated Sharpe; 100% per-asset upper bound |
| Constrained Min Variance | Minimum variance with a 20% per-asset cap |
| Constrained Max Sharpe | Maximum estimated Sharpe with a 20% per-asset cap |
| SPY | Buy-and-hold benchmark return series |

The 20% cap is an experimental design choice, not an optimized or universally appropriate allocation rule. With 15 assets it is feasible because the cap is at least 1/15.

## ETF universe

VTI, VEA, VWO, BND, TLT, IEF, LQD, HYG, GLD, VNQ, DBC, USMV, QUAL, MTUM, IWM.

## Quick start

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m src.run_research
```

The script downloads data and writes monthly returns, summary metrics, portfolio weights, and charts to `results/`.

## Interpretation and limitations

The unconstrained and constrained portfolios use the same walk-forward dates, estimation window, asset universe, risk-free-rate assumption, and transaction-cost model. This makes the weight cap the main experimental difference.

Do not assume the weight cap improves performance: compare the generated out-of-sample metrics and concentration statistics. The 20% cap may lower concentration while also changing return, volatility, turnover, and Sharpe ratio.

The repository does not hard-code hypothetical performance claims. Specific performance results should be reported only from the generated output files and should include the backtest end date. Yahoo Finance data are suitable for an educational project but are not an institutional point-in-time database. Historical backtests do not predict future performance; this project is for research and education, not investment advice.

See `config.json` for experiment settings and `tests/` for optimizer feasibility checks.
