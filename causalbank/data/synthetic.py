"""Generate reproducible synthetic banking data for causal experiments."""

import numpy as np
import pandas as pd


def generate_synthetic_bank_data(
    n_customers: int = 5_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate synthetic customer data with randomized repayment support.

    The treatment is randomly assigned. The outcome is whether the
    customer repays within 30 days.

    The true individual treatment effect is included for validating
    causal models during development. It must not be used as a model
    input feature.
    """
    if not isinstance(n_customers, int) or isinstance(n_customers, bool):
        raise TypeError("n_customers must be an integer.")

    if n_customers <= 0:
        raise ValueError("n_customers must be greater than zero.")

    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise TypeError("random_state must be an integer.")

    rng = np.random.default_rng(random_state)

    # Generate fictional customer characteristics.
    monthly_income = rng.lognormal(
        mean=np.log(35_000),
        sigma=0.45,
        size=n_customers,
    ).round(2)

    outstanding_balance = (
        monthly_income * rng.uniform(0.5, 8.0, size=n_customers)
    ).round(2)

    days_past_due = rng.integers(0, 91, size=n_customers)

    prior_missed_payments = rng.poisson(
        lam=1.2,
        size=n_customers,
    )

    credit_utilization = rng.beta(
        a=2.5,
        b=2.0,
        size=n_customers,
    ).round(3)

    # Randomly assign customers to treatment and control groups.
    # Treatment represents supportive repayment assistance.
    treatment = rng.binomial(1, 0.5, size=n_customers)

    # Create a financial-stress score for treatment-effect heterogeneity.
    financial_stress = (
        0.40 * days_past_due / 90
        + 0.30 * prior_missed_payments / 5
        + 0.30 * credit_utilization
    )

    # Calculate baseline repayment probability.
    baseline_log_odds = (
        1.0
        - 0.035 * days_past_due
        - 0.35 * prior_missed_payments
        - 1.2 * credit_utilization
        + 0.000015 * (monthly_income - 35_000)
        - 0.000002 * (outstanding_balance - 100_000)
    )

    # The intervention has a positive, heterogeneous effect.
    treatment_log_odds = 0.25 + 0.75 * financial_stress

    probability_control = 1 / (1 + np.exp(-baseline_log_odds))

    probability_treatment = 1 / (1 + np.exp(-(baseline_log_odds + treatment_log_odds)))

    # True individual treatment effect on the probability scale.
    true_ite = probability_treatment - probability_control

    # Observe the outcome under the treatment actually assigned.
    repayment_probability = np.where(
        treatment == 1,
        probability_treatment,
        probability_control,
    )

    repaid_30d = rng.binomial(1, repayment_probability)

    # Assemble the synthetic dataset.
    data = pd.DataFrame(
        {
            "customer_id": [f"SYN{i:06d}" for i in range(1, n_customers + 1)],
            "monthly_income": monthly_income,
            "outstanding_balance": outstanding_balance,
            "days_past_due": days_past_due,
            "prior_missed_payments": prior_missed_payments,
            "credit_utilization": credit_utilization,
            "treatment": treatment,
            "repaid_30d": repaid_30d,
            "true_ite": true_ite.round(6),
        }
    )

    return data
