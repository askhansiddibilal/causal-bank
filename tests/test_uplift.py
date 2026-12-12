"""Tests for uplift modeling."""

import numpy as np
import pandas as pd
import pytest

from causalbank.data.synthetic import generate_synthetic_bank_data
from causalbank.uplift.t_learner import TLearner


def prepare_data():
    """Prepare features, treatment, and outcome."""

    data = generate_synthetic_bank_data(
        n_customers=1000,
        random_state=42,
    )

    feature_columns = [
        "monthly_income",
        "outstanding_balance",
        "days_past_due",
        "prior_missed_payments",
        "credit_utilization",
    ]

    X = data[feature_columns]
    treatment = data["treatment"]
    y = data["repaid_30d"]

    return X, treatment, y


def test_t_learner_fit():
    """Test that the T-Learner trains successfully."""

    X, treatment, y = prepare_data()

    model = TLearner()
    model.fit(X, treatment, y)

    assert model.control_model is not None
    assert model.treated_model is not None


def test_predict_potential_outcomes():
    """Test potential outcome predictions."""

    X, treatment, y = prepare_data()

    model = TLearner()
    model.fit(X, treatment, y)

    predictions = model.predict_potential_outcomes(X)

    assert list(predictions.columns) == ["mu_0", "mu_1"]
    assert len(predictions) == len(X)
    assert predictions.notna().all().all()

    assert predictions["mu_0"].between(0, 1).all()
    assert predictions["mu_1"].between(0, 1).all()


def test_predict_uplift():
    """Test individual uplift predictions."""

    X, treatment, y = prepare_data()

    model = TLearner()
    model.fit(X, treatment, y)

    uplift = model.predict_uplift(X)

    assert len(uplift) == len(X)
    assert np.isfinite(uplift).all()
    assert uplift.between(-1, 1).all()


def test_prediction_before_fit_raises_error():
    """Test that prediction before fitting raises an error."""

    model = TLearner()

    X = pd.DataFrame({"income": [30000]})

    with pytest.raises(RuntimeError):
        model.predict_uplift(X)


def test_t_learner_rejects_invalid_treatment():
    """Test that invalid treatment values are rejected."""

    X, treatment, y = prepare_data()

    treatment = treatment.copy()
    treatment.iloc[0] = 2

    model = TLearner()

    with pytest.raises(ValueError):
        model.fit(X, treatment, y)


def test_t_learner_rejects_missing_features():
    """Test that missing feature values are rejected."""

    X, treatment, y = prepare_data()
    X = X.copy()
    X.iloc[0, 0] = np.nan

    model = TLearner()

    with pytest.raises(ValueError):
        model.fit(X, treatment, y)


@pytest.mark.parametrize("treatment_value", [0, 1])
def test_t_learner_rejects_missing_treatment_group(treatment_value):
    """Test that training requires both treatment groups."""

    X, treatment, y = prepare_data()
    treatment = pd.Series(
        np.full(len(treatment), treatment_value),
        index=treatment.index,
    )

    model = TLearner()

    with pytest.raises(ValueError):
        model.fit(X, treatment, y)


def test_t_learner_rejects_invalid_outcome():
    """Test that invalid outcome values are rejected."""

    X, treatment, y = prepare_data()
    y = y.copy()
    y.iloc[0] = 2

    model = TLearner()

    with pytest.raises(ValueError):
        model.fit(X, treatment, y)


def test_t_learner_rejects_single_class_in_outcome_group():
    """Test that each treatment group must contain both outcome classes."""

    X, treatment, y = prepare_data()
    y = pd.Series(np.zeros(len(y)), index=y.index)

    model = TLearner()

    with pytest.raises(ValueError):
        model.fit(X, treatment, y)


def test_prediction_rejects_mismatched_features():
    """Test that prediction rejects unexpected feature columns."""

    X, treatment, y = prepare_data()

    model = TLearner()
    model.fit(X, treatment, y)

    mismatched_X = X.rename(
        columns={"monthly_income": "different_feature"}
    )

    with pytest.raises(ValueError):
        model.predict_potential_outcomes(mismatched_X)
