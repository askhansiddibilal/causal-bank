import pandas as pd
import pytest

from causalbank.data.synthetic import generate_synthetic_bank_data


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
