from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _validate_inputs(mu: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(mu, dtype=float).reshape(-1)
    cov = np.asarray(cov, dtype=float)
    if cov.shape != (mu.size, mu.size):
        raise ValueError("Covariance matrix dimensions must match expected returns.")
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("Expected returns and covariance matrix must be finite.")
    return mu, (cov + cov.T) / 2


def _constraints() -> list[dict]:
    return [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]


def _clean_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.clip(np.asarray(weights, dtype=float), 0.0, 1.0)
    total = weights.sum()
    if total <= 0:
        raise RuntimeError("Optimizer returned invalid weights.")
    return weights / total


def minimum_variance_weights(mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Long-only, fully invested global minimum-variance weights."""
    mu, cov = _validate_inputs(mu, cov)
    n = len(mu)
    result = minimize(
        fun=lambda w: float(w @ cov @ w),
        x0=np.full(n, 1 / n),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=_constraints(),
        options={"maxiter": 2000, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Minimum-variance optimization failed: {result.message}")
    return _clean_weights(result.x)


def maximum_sharpe_weights(
    mu: np.ndarray, cov: np.ndarray, monthly_risk_free_rate: float = 0.0
) -> np.ndarray:
    """Long-only, fully invested maximum estimated-Sharpe weights."""
    mu, cov = _validate_inputs(mu, cov)
    n = len(mu)

    def negative_sharpe(w: np.ndarray) -> float:
        volatility = np.sqrt(max(float(w @ cov @ w), 1e-16))
        return -float((w @ mu - monthly_risk_free_rate) / volatility)

    result = minimize(
        fun=negative_sharpe,
        x0=np.full(n, 1 / n),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=_constraints(),
        options={"maxiter": 2000, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Maximum-Sharpe optimization failed: {result.message}")
    return _clean_weights(result.x)
