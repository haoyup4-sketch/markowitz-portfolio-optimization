"""Paired circular block bootstrap for a difference in Sharpe ratios.

Run from the repository root:  python bootstrap_sharpe.py
"""
import sys
import numpy as np
import pandas as pd

PATH = sys.argv[1] if len(sys.argv) > 1 else "results/monthly_returns.csv"
A, B = "Constrained Max Sharpe", "Equal Weight"
N_RESAMPLES = 10_000
BLOCK_LENGTHS = [3, 6, 12]          # months; 6 is the main result
MONTHLY_RF = 1.02 ** (1 / 12) - 1   # same 2% annual assumption as the backtest
SEED = 42


def sharpe(x):
    """Annualized Sharpe ratio along the last axis."""
    return (x.mean(axis=-1) - MONTHLY_RF) / x.std(axis=-1, ddof=1) * np.sqrt(12)


def block_indices(n, block, rng):
    """Pick random start months, take `block` months in a row, wrap at the end."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(N_RESAMPLES, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)) % n
    return idx.reshape(N_RESAMPLES, -1)[:, :n]


df = pd.read_csv(PATH)
a, b = df[A].to_numpy(), df[B].to_numpy()
print(f"{A}: {sharpe(a):.3f}   {B}: {sharpe(b):.3f}   difference: {sharpe(a) - sharpe(b):.3f}")

for block in BLOCK_LENGTHS:
    rng = np.random.default_rng(SEED)
    idx = block_indices(len(a), block, rng)
    # The same months are used for both portfolios, so the comparison is paired.
    diff = sharpe(a[idx]) - sharpe(b[idx])
    lo, hi = np.percentile(diff, [2.5, 97.5])
    print(f"block = {block:2d} months   95% interval: [{lo:.3f}, {hi:.3f}]   share above zero: {(diff > 0).mean():.1%}")
