import pandas as pd
import pytest

from causalbank.causal.effect import estimate_ate


def test_ate_with_known_values():
    data = pd.DataFrame(
        {
            "treatment": [1, 1, 1, 1, 0, 0, 0, 0],
            "repaid_30d": [1, 1, 1, 0, 1, 0, 0, 0],
        }
    )

    result = estimate_ate(data)

    assert result["treatment_rate"] == 0.75
    assert result["control_rate"] == 0.25
    assert result["ate"] == 0.50
    assert result["treatment_count"] == 4
    assert result["control_count"] == 4


def test_ate_with_synthetic_data():
    from causalbank.data.synthetic import generate_synthetic_bank_data

    data = generate_synthetic_bank_data(n_customers=5000)
    result = estimate_ate(data)

    assert -1 <= result["ate"] <= 1
    assert result["treatment_count"] + result["control_count"] == 5000


def test_custom_column_names():
    data = pd.DataFrame(
        {
            "assigned": [1, 1, 0, 0],
            "repaid": [1, 1, 0, 0],
        }
    )

    result = estimate_ate(
        data,
        treatment_column="assigned",
        outcome_column="repaid",
    )

    assert result["ate"] == 1.0


def test_missing_column():
    data = pd.DataFrame({"treatment": [0, 1]})

    with pytest.raises(ValueError, match="Missing required columns"):
        estimate_ate(data)


def test_empty_data():
    data = pd.DataFrame(columns=["treatment", "repaid_30d"])

    with pytest.raises(ValueError, match="must not be empty"):
        estimate_ate(data)


def test_missing_values():
    data = pd.DataFrame(
        {
            "treatment": [0, 1],
            "repaid_30d": [0, None],
        }
    )

    with pytest.raises(ValueError, match="missing values"):
        estimate_ate(data)


def test_invalid_treatment_values():
    data = pd.DataFrame(
        {
            "treatment": [0, 2],
            "repaid_30d": [0, 1],
        }
    )

    with pytest.raises(ValueError, match="only 0 and 1"):
        estimate_ate(data)


def test_invalid_outcome_values():
    data = pd.DataFrame(
        {
            "treatment": [0, 1],
            "repaid_30d": [0, 2],
        }
    )

    with pytest.raises(ValueError, match="only 0 and 1"):
        estimate_ate(data)


def test_missing_treatment_group():
    data = pd.DataFrame(
        {
            "treatment": [1, 1, 1],
            "repaid_30d": [1, 0, 1],
        }
    )

    with pytest.raises(ValueError, match="Both treatment and control"):
        estimate_ate(data)
