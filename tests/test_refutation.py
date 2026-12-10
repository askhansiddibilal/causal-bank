"""Tests for DoWhy causal effect refutation."""

from causalbank.causal.model import (
    build_causal_model,
    estimate_causal_effect,
)
from causalbank.causal.refutation import refute_causal_effect
from causalbank.data.synthetic import generate_synthetic_bank_data


def test_placebo_treatment_refutation():
    """Test that placebo treatment refutation runs successfully."""

    data = generate_synthetic_bank_data(
        n_customers=1000,
        random_state=42,
    )

    model = build_causal_model(data)
    estimate = estimate_causal_effect(model)

    result = refute_causal_effect(
        model,
        estimate,
        num_simulations=10,
        random_state=42,
    )

    assert result is not None
    assert hasattr(result, "new_effect")


def test_random_common_cause_refutation():
    """Test that random common cause refutation runs successfully."""

    data = generate_synthetic_bank_data(
        n_customers=1000,
        random_state=42,
    )

    model = build_causal_model(data)
    estimate = estimate_causal_effect(model)

    result = refute_causal_effect(
        model,
        estimate,
        method_name="random_common_cause",
        num_simulations=10,
        random_state=42,
    )

    assert result is not None
    assert hasattr(result, "new_effect")


def test_data_subset_refutation():
    """Test that data subset refutation runs successfully."""

    data = generate_synthetic_bank_data(
        n_customers=1000,
        random_state=42,
    )

    model = build_causal_model(data)
    estimate = estimate_causal_effect(model)

    result = refute_causal_effect(
        model,
        estimate,
        method_name="data_subset_refuter",
        subset_fraction=0.8,
        num_simulations=10,
        random_state=42,
    )

    assert result is not None
    assert hasattr(result, "new_effect")
