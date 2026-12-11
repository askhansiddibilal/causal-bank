"""Evaluate uplift using inverse-propensity-weighted cumulative gain."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from causalbank.data.synthetic import generate_synthetic_bank_data
from causalbank.uplift.t_learner import TLearner


def calculate_gain_curve(
    treatment,
    outcome,
    ranking_score,
    propensity=0.5,
):
    """Calculate an IPW cumulative gain curve."""

    treatment = np.asarray(treatment)
    outcome = np.asarray(outcome)
    ranking_score = np.asarray(ranking_score)

    if not (len(treatment) == len(outcome) == len(ranking_score)):
        raise ValueError("All input arrays must have equal lengths.")

    if not 0 < propensity < 1:
        raise ValueError("Propensity must be between 0 and 1.")

    if len(treatment) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    order = np.argsort(ranking_score)[::-1]

    sorted_treatment = treatment[order]
    sorted_outcome = outcome[order]

    # Inverse-propensity-weighted treatment effect contribution.
    contributions = sorted_treatment * sorted_outcome / propensity - (
        1 - sorted_treatment
    ) * sorted_outcome / (1 - propensity)

    cumulative_gain = np.cumsum(contributions) / len(treatment)

    fractions = np.arange(1, len(treatment) + 1) / len(treatment)

    # Include the origin for correct numerical integration.
    fractions = np.insert(fractions, 0, 0.0)
    cumulative_gain = np.insert(cumulative_gain, 0, 0.0)

    return fractions, cumulative_gain


def calculate_auuc(fractions, gain):
    """Calculate area under the cumulative gain curve."""

    return float(np.trapezoid(gain, fractions))


def calculate_qini_coefficient(fractions, gain, endpoint):
    """Calculate area above the random-targeting diagonal."""

    random_baseline = fractions * endpoint

    return float(np.trapezoid(gain - random_baseline, fractions))


def main():
    """Train and evaluate the uplift model."""

    data = generate_synthetic_bank_data(
        n_customers=10_000,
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
    outcome = data["repaid_30d"]
    true_ite = data["true_ite"]

    (
        X_train,
        X_test,
        treatment_train,
        treatment_test,
        y_train,
        y_test,
        _,
        true_ite_test,
    ) = train_test_split(
        X,
        treatment,
        outcome,
        true_ite,
        test_size=0.30,
        random_state=42,
    )

    model = TLearner(
        base_model=RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=200,
            random_state=42,
            n_jobs=-1,
        )
    )

    model.fit(
        X_train,
        treatment_train,
        y_train,
    )

    predicted_uplift = model.predict_uplift(X_test)

    # Known randomized treatment assignment probability.
    propensity = 0.5

    model_fraction, model_gain = calculate_gain_curve(
        treatment_test,
        y_test,
        predicted_uplift,
        propensity,
    )

    random_scores = np.random.default_rng(42).random(len(X_test))

    random_fraction, random_gain = calculate_gain_curve(
        treatment_test,
        y_test,
        random_scores,
        propensity,
    )

    # Synthetic oracle: ranks customers using known true individual effects.
    oracle_fraction, oracle_gain = calculate_gain_curve(
        treatment_test,
        y_test,
        true_ite_test,
        propensity,
    )

    model_auuc = calculate_auuc(model_fraction, model_gain)
    random_auuc = calculate_auuc(random_fraction, random_gain)
    oracle_auuc = calculate_auuc(oracle_fraction, oracle_gain)

    endpoint = model_gain[-1]

    model_qini = calculate_qini_coefficient(
        model_fraction,
        model_gain,
        endpoint,
    )

    random_qini = calculate_qini_coefficient(
        random_fraction,
        random_gain,
        endpoint,
    )

    oracle_qini = calculate_qini_coefficient(
        oracle_fraction,
        oracle_gain,
        endpoint,
    )

    print("\nCORRECTED UPLIFT EVALUATION")
    print("=" * 70)
    print(f"Test customers: {len(X_test)}")
    print(f"Treatment propensity: {propensity:.2f}")
    print("-" * 70)

    print(f"Model AUUC:  {model_auuc:.6f}")
    print(f"Random AUUC: {random_auuc:.6f}")
    print(f"Oracle AUUC: {oracle_auuc:.6f}")

    print("-" * 70)

    print(f"Model Qini coefficient:  {model_qini:.6f}")
    print(f"Random Qini coefficient: {random_qini:.6f}")
    print(f"Oracle Qini coefficient: {oracle_qini:.6f}")

    print("=" * 70)

    plt.figure(figsize=(10, 6))

    plt.plot(
        model_fraction,
        model_gain,
        label="T-Learner",
    )

    plt.plot(
        random_fraction,
        random_gain,
        label="Random targeting",
        linestyle="--",
    )

    plt.plot(
        oracle_fraction,
        oracle_gain,
        label="Oracle (true ITE ranking)",
        linestyle=":",
    )

    plt.plot(
        model_fraction,
        model_fraction * endpoint,
        label="Random-targeting diagonal",
        linestyle="-.",
    )

    plt.xlabel("Fraction of customers targeted")
    plt.ylabel("Cumulative incremental gain per customer")
    plt.title("CAUSAL-BANK: IPW Uplift Gain Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "research/uplift_curve.png",
        dpi=300,
    )

    plt.show()

    print("\nSaved corrected plot to research/uplift_curve.png")


if __name__ == "__main__":
    main()
