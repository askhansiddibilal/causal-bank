"""Tests for DoWhy causal model construction and estimation."""

import pytest

from causalbank.causal.effect import estimate_ate
from causalbank.causal.model import (
    build_causal_model,
    estimate_causal_effect,
)
from causalbank.data.synthetic import generate_synthetic_bank_data


def test_build_causal_model():
    """Test that a DoWhy causal model can be constructed."""

    data = generate_synthetic_bank_data(n_customers=500)

    model = build_causal_model(data)

    assert model is not None
    assert model.identify_effect() is not None


def test_build_causal_model_rejects_missing_columns():
    """Test that missing required columns raise a ValueError."""

    data = generate_synthetic_bank_data(n_customers=100)
    data = data.drop(columns=["monthly_income"])

    with pytest.raises(ValueError, match="Missing required columns"):
        build_causal_model(data)


def test_build_causal_model_rejects_empty_data():
    """Test that empty input data raises a ValueError."""

    data = generate_synthetic_bank_data(n_customers=100)
    empty_data = data.iloc[0:0]

    with pytest.raises(ValueError, match="must not be empty"):
        build_causal_model(empty_data)


def test_dowhy_ate_matches_difference_in_means():
    """Test that DoWhy agrees with the existing ATE estimator."""

    data = generate_synthetic_bank_data(n_customers=1000)

    basic_estimate = estimate_ate(data)
    model = build_causal_model(data)
    dowhy_estimate = estimate_causal_effect(model)

    assert dowhy_estimate.value == pytest.approx(
        basic_estimate["ate"],
        abs=1e-10,
    )
