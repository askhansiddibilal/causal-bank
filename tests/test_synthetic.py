import numpy as np
import pandas as pd
import pytest

from causalbank.data.synthetic import (
    VALID_SCENARIOS,
    generate_synthetic_bank_data,
)


def test_default_dataset_shape():
    data = generate_synthetic_bank_data()

    assert data.shape == (5000, 9)


def test_custom_dataset_size():
    data = generate_synthetic_bank_data(n_customers=100)

    assert len(data) == 100


def test_required_columns_exist():
    data = generate_synthetic_bank_data()

    expected_columns = {
        "customer_id",
        "monthly_income",
        "outstanding_balance",
        "days_past_due",
        "prior_missed_payments",
        "credit_utilization",
        "treatment",
        "repaid_30d",
        "true_ite",
    }

    assert set(data.columns) == expected_columns


def test_treatment_and_outcome_are_binary():
    data = generate_synthetic_bank_data()

    assert set(data["treatment"].unique()).issubset({0, 1})
    assert set(data["repaid_30d"].unique()).issubset({0, 1})


def test_data_is_reproducible():
    first = generate_synthetic_bank_data(random_state=42)
    second = generate_synthetic_bank_data(random_state=42)

    pd.testing.assert_frame_equal(first, second)


def test_different_seeds_generate_different_data():
    first = generate_synthetic_bank_data(random_state=42)
    second = generate_synthetic_bank_data(random_state=123)

    assert not first.equals(second)


def test_customer_ids_are_unique():
    data = generate_synthetic_bank_data()

    assert data["customer_id"].is_unique


def test_financial_features_are_valid():
    data = generate_synthetic_bank_data()

    assert (data["monthly_income"] > 0).all()
    assert (data["outstanding_balance"] > 0).all()
    assert data["days_past_due"].between(0, 90).all()
    assert (data["prior_missed_payments"] >= 0).all()
    assert data["credit_utilization"].between(0, 1).all()


def test_true_treatment_effect_is_positive():
    data = generate_synthetic_bank_data()

    assert (data["true_ite"] > 0).all()


@pytest.mark.parametrize("n_customers", [0, -1])
def test_invalid_customer_count(n_customers):
    with pytest.raises(ValueError):
        generate_synthetic_bank_data(n_customers=n_customers)


def test_invalid_customer_count_type():
    with pytest.raises(TypeError):
        generate_synthetic_bank_data(n_customers=10.5)


def test_all_supported_scenarios_generate_data():
    for scenario in VALID_SCENARIOS:
        data = generate_synthetic_bank_data(
            n_customers=1000,
            random_state=42,
            scenario=scenario,
        )

        assert len(data) == 1000
        assert data["treatment"].isin([0, 1]).all()
        assert data["repaid_30d"].isin([0, 1]).all()


def test_scenario_data_is_reproducible():
    first = generate_synthetic_bank_data(
        random_state=42,
        scenario="weak_effect",
    )
    second = generate_synthetic_bank_data(
        random_state=42,
        scenario="weak_effect",
    )

    pd.testing.assert_frame_equal(first, second)


def test_invalid_scenario_raises_value_error():
    with pytest.raises(ValueError, match="Unknown scenario"):
        generate_synthetic_bank_data(scenario="unknown")


def test_invalid_scenario_type_raises_type_error():
    with pytest.raises(TypeError, match="scenario must be a string"):
        generate_synthetic_bank_data(scenario=123)


def test_constant_effect_scenario_has_constant_ite():
    data = generate_synthetic_bank_data(
        n_customers=5000,
        scenario="constant_effect",
    )

    assert np.allclose(data["true_ite"], 0.05)


def test_weak_effect_is_smaller_than_baseline():
    baseline = generate_synthetic_bank_data(
        scenario="baseline",
    )
    weak = generate_synthetic_bank_data(
        scenario="weak_effect",
    )

    assert weak["true_ite"].mean() < baseline["true_ite"].mean()


def test_strong_heterogeneity_has_greater_ite_variation():
    baseline = generate_synthetic_bank_data(
        scenario="baseline",
    )
    strong = generate_synthetic_bank_data(
        scenario="strong_heterogeneity",
    )

    assert strong["true_ite"].std() > baseline["true_ite"].std()


def test_heterogeneous_assignment_depends_on_financial_stress():
    data = generate_synthetic_bank_data(
        n_customers=10000,
        random_state=42,
        scenario="heterogeneous_assignment",
    )

    financial_stress = (
        0.40 * data["days_past_due"] / 90
        + 0.30 * data["prior_missed_payments"] / 5
        + 0.30 * data["credit_utilization"]
    )

    association = np.corrcoef(
        data["treatment"],
        financial_stress,
    )[0, 1]

    assert association > 0.05


@pytest.mark.parametrize(
    "scenario",
    ["moderate_heterogeneity", "high_heterogeneity_matched"],
)
def test_matched_scenarios_preserve_baseline_mean_ite(scenario):
    baseline = generate_synthetic_bank_data(
        n_customers=10000,
        random_state=42,
        scenario="baseline",
    )

    data = generate_synthetic_bank_data(
        n_customers=10000,
        random_state=42,
        scenario=scenario,
    )

    assert np.isclose(
        data["true_ite"].mean(),
        baseline["true_ite"].mean(),
        atol=1e-6,
    )


def test_matched_scenarios_have_ordered_heterogeneity():
    baseline = generate_synthetic_bank_data(
        n_customers=10000,
        random_state=42,
        scenario="baseline",
    )

    moderate = generate_synthetic_bank_data(
        n_customers=10000,
        random_state=42,
        scenario="moderate_heterogeneity",
    )

    high = generate_synthetic_bank_data(
        n_customers=10000,
        random_state=42,
        scenario="high_heterogeneity_matched",
    )

    assert moderate["true_ite"].std() < baseline["true_ite"].std()
    assert high["true_ite"].std() > baseline["true_ite"].std()


@pytest.mark.parametrize(
    "scenario",
    ["moderate_heterogeneity", "high_heterogeneity_matched"],
)
def test_matched_scenarios_have_valid_treatment_probabilities(scenario):
    data = generate_synthetic_bank_data(
        n_customers=10000,
        random_state=42,
        scenario=scenario,
    )

    baseline_log_odds = (
        1.0
        - 0.035 * data["days_past_due"].to_numpy()
        - 0.35 * data["prior_missed_payments"].to_numpy()
        - 1.2 * data["credit_utilization"].to_numpy()
        + 0.000015 * (data["monthly_income"].to_numpy() - 35000)
        - 0.000002 * (data["outstanding_balance"].to_numpy() - 100000)
    )

    probability_control = 1 / (1 + np.exp(-baseline_log_odds))
    probability_treatment = probability_control + data["true_ite"].to_numpy()

    assert (data["true_ite"] > 0).all()
    assert (probability_treatment > 0).all()
    assert (probability_treatment < 1).all()


@pytest.mark.parametrize(
    "scenario",
    ["moderate_heterogeneity", "high_heterogeneity_matched"],
)
def test_new_scenarios_are_reproducible(scenario):
    first = generate_synthetic_bank_data(
        random_state=42,
        scenario=scenario,
    )

    second = generate_synthetic_bank_data(
        random_state=42,
        scenario=scenario,
    )

    pd.testing.assert_frame_equal(first, second)
