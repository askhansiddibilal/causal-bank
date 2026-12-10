import numpy as np
import pandas as pd
import pytest

from causalbank.causal.inference import estimate_ate_inference


def test_inference_with_known_values():
    data = pd.DataFrame(
        {
            "treatment": [1, 1, 1, 1, 0, 0, 0, 0],
            "repaid_30d": [1, 1, 1, 0, 1, 0, 0, 0],
        }
    )

    result = estimate_ate_inference(data)

    assert result["treatment_rate"] == 0.75
    assert result["control_rate"] == 0.25
    assert result["ate"] == 0.50
    assert result["treatment_count"] == 4
    assert result["control_count"] == 4
    assert result["standard_error"] == pytest.approx(np.sqrt(0.09375))
    assert result["p_value"] == pytest.approx(0.10247, abs=0.0001)


def test_confidence_interval_contains_ate():
    from causalbank.data.synthetic import generate_synthetic_bank_data

    data = generate_synthetic_bank_data(n_customers=5000)
    result = estimate_ate_inference(data)

    assert (
        result["confidence_interval_lower"]
        <= result["ate"]
        <= result["confidence_interval_upper"]
    )


def test_confidence_interval_order():
    from causalbank.data.synthetic import generate_synthetic_bank_data

    data = generate_synthetic_bank_data()
    result = estimate_ate_inference(data)

    assert result["confidence_interval_lower"] < result["confidence_interval_upper"]


def test_custom_confidence_level():
    data = pd.DataFrame(
        {
            "treatment": [1, 1, 1, 1, 0, 0, 0, 0],
            "repaid_30d": [1, 1, 1, 0, 1, 0, 0, 0],
        }
    )

    result = estimate_ate_inference(data, confidence_level=0.90)

    assert result["confidence_level"] == 0.90


def test_invalid_confidence_level():
    data = pd.DataFrame(
        {
            "treatment": [1, 0],
            "repaid_30d": [1, 0],
        }
    )

    with pytest.raises(ValueError, match="confidence_level"):
        estimate_ate_inference(data, confidence_level=1.0)


def test_missing_column():
    data = pd.DataFrame({"treatment": [0, 1]})

    with pytest.raises(ValueError, match="Missing required columns"):
        estimate_ate_inference(data)


def test_empty_data():
    data = pd.DataFrame(columns=["treatment", "repaid_30d"])

    with pytest.raises(ValueError, match="must not be empty"):
        estimate_ate_inference(data)


def test_missing_values():
    data = pd.DataFrame(
        {
            "treatment": [0, 1],
            "repaid_30d": [0, None],
        }
    )

    with pytest.raises(ValueError, match="missing values"):
        estimate_ate_inference(data)


def test_invalid_treatment_values():
    data = pd.DataFrame(
        {
            "treatment": [0, 2],
            "repaid_30d": [0, 1],
        }
    )

    with pytest.raises(ValueError, match="only 0 and 1"):
        estimate_ate_inference(data)


def test_invalid_outcome_values():
    data = pd.DataFrame(
        {
            "treatment": [0, 1],
            "repaid_30d": [0, 2],
        }
    )

    with pytest.raises(ValueError, match="only 0 and 1"):
        estimate_ate_inference(data)


def test_missing_treatment_group():
    data = pd.DataFrame(
        {
            "treatment": [1, 1, 1],
            "repaid_30d": [1, 0, 1],
        }
    )

    with pytest.raises(ValueError, match="Both treatment and control"):
        estimate_ate_inference(data)


def test_zero_standard_error():
    data = pd.DataFrame(
        {
            "treatment": [1, 1, 0, 0],
            "repaid_30d": [1, 1, 1, 1],
        }
    )

    result = estimate_ate_inference(data)

    assert result["standard_error"] == 0
    assert result["ate"] == 0
    assert result["p_value"] == 1.0
