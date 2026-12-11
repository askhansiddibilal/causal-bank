"""Measure how much oracle targeting gain the model captures."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from causalbank.data.synthetic import generate_synthetic_bank_data
from causalbank.uplift.t_learner import TLearner


def main():
    """Evaluate model policy efficiency against an oracle."""

    data = generate_synthetic_bank_data(
        n_customers=10_000,
        random_state=42,
    )

    features = [
        "monthly_income",
        "outstanding_balance",
        "days_past_due",
        "prior_missed_payments",
        "credit_utilization",
    ]

    X = data[features]
    treatment = data["treatment"]
    outcome = data["repaid_30d"]
    true_ite = data["true_ite"]

    (
        X_train,
        X_remaining,
        treatment_train,
        _,
        y_train,
        _,
        _,
        _,
    ) = train_test_split(
        X,
        treatment,
        outcome,
        true_ite,
        test_size=0.30,
        random_state=42,
    )

    (
        X_test,
        _,
        _,
        _,
        _,
        _,
        true_ite_test,
        _,
    ) = train_test_split(
        X_remaining,
        treatment.iloc[X_remaining.index],
        outcome.iloc[X_remaining.index],
        true_ite.iloc[X_remaining.index],
        test_size=0.50,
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

    model.fit(X_train, treatment_train, y_train)
    predictions = model.predict_uplift(X_test)

    results = pd.DataFrame(
        {
            "predicted_ite": np.asarray(predictions),
            "true_ite": np.asarray(true_ite_test),
        }
    )

    random_value = results["true_ite"].mean()

    print("\nPOLICY EFFICIENCY EVALUATION")
    print("=" * 72)
    print(f"Random policy value: {random_value:.6f}")
    print("-" * 72)

    for fraction in [0.10, 0.20, 0.30, 0.50]:
        count = max(1, int(len(results) * fraction))

        model_value = results.nlargest(
            count,
            "predicted_ite",
        )["true_ite"].mean()

        oracle_value = results.nlargest(
            count,
            "true_ite",
        )["true_ite"].mean()

        model_gain = model_value - random_value
        oracle_gain = oracle_value - random_value

        efficiency = model_gain / oracle_gain if oracle_gain > 0 else np.nan

        print(
            f"Top {fraction:>3.0%} | "
            f"Model gain: {model_gain:.6f} | "
            f"Oracle gain: {oracle_gain:.6f} | "
            f"Efficiency: {efficiency:.2%}"
        )

    print("=" * 72)


if __name__ == "__main__":
    main()
