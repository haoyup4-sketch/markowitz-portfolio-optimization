import numpy as np

from src.optimization import minimum_variance_weights, maximum_sharpe_weights


def test_optimizer_weights_are_feasible():
    mu = np.array([0.006, 0.008, 0.005])
    cov = np.array([
        [0.0020, 0.0003, 0.0002],
        [0.0003, 0.0030, 0.0004],
        [0.0002, 0.0004, 0.0015],
    ])
    for weights in [
        minimum_variance_weights(mu, cov),
        maximum_sharpe_weights(mu, cov, monthly_risk_free_rate=0.001),
    ]:
        assert np.all(weights >= -1e-8)
        assert np.all(weights <= 1 + 1e-8)
        assert np.isclose(weights.sum(), 1.0)


def test_minimum_variance_prefers_lower_risk_asset_when_uncorrelated():
    mu = np.array([0.01, 0.01])
    cov = np.diag([0.01, 0.001])
    weights = minimum_variance_weights(mu, cov)
    assert weights[1] > weights[0]
