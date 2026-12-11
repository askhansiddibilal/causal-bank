"""Evaluate customer targeting using predicted treatment effects."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from causalbank.data.synthetic import generate_synthetic_bank_data
from causalbank.uplift.t_learner import TLearner


def main():
    """Compare model-based targeting with random and oracle targeting."""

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

    base_model = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=200,
        random_state=42,
        n_jobs=-1,
    )

    model = TLearner(base_model=base_model)
    model.fit(X_train, treatment_train, y_train)

    predicted_ite = model.predict_uplift(X_test)

    results = pd.DataFrame(
        {
            "predicted_ite": np.asarray(predicted_ite),
            "true_ite": np.asarray(true_ite_test),
        }
    )

    random_policy_value = results["true_ite"].mean()

    print("\nUPLIFT POLICY EVALUATION")
    print("=" * 75)
    print(f"Test customers: {len(results)}")
    print(f"Random selection benchmark: {random_policy_value:.6f}")
    print("-" * 75)

    print(
        f"{'Targeted group':<18}"
        f"{'Model policy':>16}"
        f"{'Random policy':>17}"
        f"{'Oracle policy':>17}"
    )

    for fraction in [0.10, 0.20, 0.30, 0.50]:
        count = max(1, int(len(results) * fraction))

        model_selected = results.nlargest(
            count,
            "predicted_ite",
        )

        oracle_selected = results.nlargest(
            count,
            "true_ite",
        )

        model_value = model_selected["true_ite"].mean()
        oracle_value = oracle_selected["true_ite"].mean()

        print(
            f"{fraction:>6.0%}             "
            f"{model_value:>10.6f}      "
            f"{random_policy_value:>10.6f}      "
            f"{oracle_value:>10.6f}"
        )

    print("=" * 75)


if __name__ == "__main__":
    main()
