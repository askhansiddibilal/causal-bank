"""Generate reproducible synthetic banking data for causal experiments."""

import numpy as np
import pandas as pd

VALID_SCENARIOS = {
    "baseline",
    "weak_effect",
    "strong_heterogeneity",
    "constant_effect",
    "heterogeneous_assignment",
    "moderate_heterogeneity",
    "high_heterogeneity_matched",
}


def generate_synthetic_bank_data(
    n_customers: int = 5_000,
    random_state: int = 42,
    scenario: str = "baseline",
) -> pd.DataFrame:
    """Generate synthetic banking data for causal experiments.

    Scenarios:
        baseline: Original randomized data-generating process.
        weak_effect: Smaller positive treatment effects.
        strong_heterogeneity: Greater treatment-effect heterogeneity.
        constant_effect: Constant effect on the probability scale.
        heterogeneous_assignment: Treatment depends on observed
            financial characteristics.
        moderate_heterogeneity: Lower treatment-effect variation than
            baseline, with a matched average treatment effect.
        high_heterogeneity_matched: Greater treatment-effect variation
            than baseline, with a matched average treatment effect.

    The true individual treatment effect is included for synthetic
    validation only. It must never be used as a model input feature.
    """
    if not isinstance(n_customers, int) or isinstance(n_customers, bool):
        raise TypeError("n_customers must be an integer.")

    if n_customers <= 0:
        raise ValueError("n_customers must be greater than zero.")

    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise TypeError("random_state must be an integer.")

    if not isinstance(scenario, str):
        raise TypeError("scenario must be a string.")

    if scenario not in VALID_SCENARIOS:
        raise ValueError(
            f"Unknown scenario '{scenario}'. "
            f"Choose one of: {', '.join(sorted(VALID_SCENARIOS))}."
        )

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

    # Financial stress drives treatment-effect heterogeneity.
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

    probability_control = 1 / (1 + np.exp(-baseline_log_odds))

    # Define treatment effects.
    if scenario == "constant_effect":
        # Exactly 0.05 absolute increase for every customer.
        probability_control = 0.90 * probability_control
        probability_treatment = probability_control + 0.05

    elif scenario in {
        "moderate_heterogeneity",
        "high_heterogeneity_matched",
    }:
        # Reproduce the original baseline treatment effects for
        # these exact customer characteristics.
        baseline_treatment_log_odds = 0.25 + 0.75 * financial_stress

        baseline_probability_treatment = 1 / (
            1 + np.exp(-(baseline_log_odds + baseline_treatment_log_odds))
        )

        baseline_ite = baseline_probability_treatment - probability_control

        target_ate = baseline_ite.mean()

        # Standardize financial stress safely.
        stress_std = financial_stress.std()

        if stress_std <= np.finfo(float).eps:
            # No measurable variation exists in this dataset.
            standardized_stress = np.zeros_like(financial_stress)
        else:
            standardized_stress = (
                financial_stress - financial_stress.mean()
            ) / stress_std

        # Exponentially vary individual effects according to
        # standardized financial stress.
        if scenario == "moderate_heterogeneity":
            heterogeneity_strength = 0.25
        else:
            heterogeneity_strength = 0.50

        weights = np.exp(heterogeneity_strength * standardized_stress)

        # Keep treatment probabilities strictly below one.
        maximum_ite = np.nextafter(1.0, 0.0) - probability_control

        if maximum_ite.mean() <= target_ate:
            raise ValueError(
                "Unable to construct valid treatment probabilities "
                "for this synthetic dataset."
            )

        # Calibrate the scale so the average ITE matches the baseline.
        lower_scale = 0.0
        upper_scale = target_ate / weights.mean()

        while (
            np.minimum(
                upper_scale * weights,
                maximum_ite,
            ).mean()
            < target_ate
        ):
            upper_scale *= 2

        for _ in range(60):
            candidate_scale = (lower_scale + upper_scale) / 2

            candidate_ite = np.minimum(
                candidate_scale * weights,
                maximum_ite,
            )

            if candidate_ite.mean() < target_ate:
                lower_scale = candidate_scale
            else:
                upper_scale = candidate_scale

        calibrated_scale = (lower_scale + upper_scale) / 2

        true_ite = np.minimum(
            calibrated_scale * weights,
            maximum_ite,
        )

        probability_treatment = probability_control + true_ite

    else:
        if scenario == "weak_effect":
            treatment_log_odds = 0.25 * (0.25 + 0.75 * financial_stress)

        elif scenario == "strong_heterogeneity":
            treatment_log_odds = 0.25 + 2.0 * financial_stress

        else:
            # Original baseline treatment effect.
            treatment_log_odds = 0.25 + 0.75 * financial_stress

        probability_treatment = 1 / (
            1 + np.exp(-(baseline_log_odds + treatment_log_odds))
        )

    # Ground-truth individual treatment effect.
    if scenario not in {
        "moderate_heterogeneity",
        "high_heterogeneity_matched",
    }:
        true_ite = probability_treatment - probability_control

    # Generate treatment assignment.
    if scenario == "heterogeneous_assignment":
        # Treatment probability depends on observed financial stress.
        propensity_score = 1 / (1 + np.exp(-(-0.8 + 1.6 * financial_stress)))

        treatment = rng.binomial(
            1,
            propensity_score,
            size=n_customers,
        )
    else:
        treatment = rng.binomial(1, 0.5, size=n_customers)

    # Observe outcome under the treatment actually assigned.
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
