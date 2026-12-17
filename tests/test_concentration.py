import numpy as np
import pandas as pd
import pytest

from src.concentration import calculate_concentration, summarize_concentration


def test_equal_weight_hhi_and_effective_number():
    weights = pd.DataFrame(
        {
            "date": ["2024-01-31"],
            "portfolio": ["Equal Weight"],
            "turnover": [0.0],
            "A": [0.25],
            "B": [0.25],
            "C": [0.25],
            "D": [0.25],
        }
    )
    result = calculate_concentration(weights).iloc[0]
    assert result["hhi"] == pytest.approx(0.25)
    assert result["effective_number_of_assets"] == pytest.approx(4.0)
    assert result["max_weight"] == pytest.approx(0.25)
    assert result["top_3_weight"] == pytest.approx(0.75)


def test_concentration_distinguishes_concentrated_and_diversified_weights():
    weights = pd.DataFrame(
        [
            {"date": "2024-01-31", "portfolio": "Concentrated",
             "A": 0.7, "B": 0.1, "C": 0.1, "D": 0.1},
            {"date": "2024-01-31", "portfolio": "Diversified",
             "A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
        ]
    )
    result = calculate_concentration(weights).set_index("portfolio")
    assert result.loc["Concentrated", "hhi"] > result.loc["Diversified", "hhi"]
    assert (
        result.loc["Concentrated", "effective_number_of_assets"]
        < result.loc["Diversified", "effective_number_of_assets"]
    )


def test_invalid_weight_rows_are_rejected():
    weights = pd.DataFrame(
        [{"date": "2024-01-31", "portfolio": "Bad", "A": 0.8, "B": 0.3}]
    )
    with pytest.raises(ValueError, match="sum to 1"):
        calculate_concentration(weights)


def test_summary_groups_concentration_metrics_by_portfolio():
    monthly = pd.DataFrame(
        {
            "portfolio": ["A", "A", "B"],
            "hhi": [0.25, 0.30, 0.50],
            "effective_number_of_assets": [4.0, 3.333333, 2.0],
            "max_weight": [0.25, 0.30, 0.50],
            "top_3_weight": [0.75, 0.80, 0.90],
        }
    )
    summary = summarize_concentration(monthly)
    assert summary.loc["A", "hhi_mean"] == pytest.approx(0.275)
    assert summary.loc["B", "hhi_max"] == pytest.approx(0.50)
