"""Diagnose T-Learner prediction quality and uplift ranking."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from causalbank.data.synthetic import generate_synthetic_bank_data
from causalbank.uplift.t_learner import TLearner


def main():
    """Evaluate predicted treatment effects on held-out data."""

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

    X_train, X_test, treatment_train, _, y_train, _, _, true_ite_test = (
        train_test_split(
            X,
            treatment,
            outcome,
            true_ite,
            test_size=0.30,
            random_state=42,
        )
    )

    model = TLearner()
    model.fit(X_train, treatment_train, y_train)

    predicted_ite = model.predict_uplift(X_test)

    results = pd.DataFrame(
        {
            "predicted_ite": predicted_ite,
            "true_ite": true_ite_test,
        }
    )

    results["uplift_group"] = pd.qcut(
        results["predicted_ite"],
        q=10,
        duplicates="drop",
    )

    decile_results = (
        results.groupby("uplift_group", observed=True)
        .agg(
            customers=("true_ite", "size"),
            mean_predicted_ite=("predicted_ite", "mean"),
            mean_true_ite=("true_ite", "mean"),
        )
        .reset_index()
    )

    print("\nT-LEARNER PREDICTION DIAGNOSTICS")
    print("=" * 65)

    print(f"Mean predicted ITE:       {predicted_ite.mean():.6f}")
    print(f"Mean true ITE:            {true_ite_test.mean():.6f}")
    print(f"Predicted ITE std:        {predicted_ite.std():.6f}")
    print(f"True ITE std:             {true_ite_test.std():.6f}")
    print(
        "Prediction correlation:  "
        f"{np.corrcoef(predicted_ite, true_ite_test)[0, 1]:.6f}"
    )

    print("\nPREDICTED UPLIFT GROUP ANALYSIS")
    print("-" * 65)
    print(decile_results.to_string(index=False))
    print("=" * 65)


if __name__ == "__main__":
    main()
