"""Estimate uncertainty in uplift targeting using bootstrap intervals."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from causalbank.data.synthetic import generate_synthetic_bank_data
from causalbank.uplift.t_learner import TLearner


def bootstrap_policy_gain(
    predictions,
    true_ite,
    n_bootstrap=1000,
    random_state=42,
):
    """Estimate targeting gain and its bootstrap confidence interval."""

    predictions = np.asarray(predictions)
    true_ite = np.asarray(true_ite)

    rng = np.random.default_rng(random_state)
    n = len(true_ite)
    selected_count = max(1, int(n * 0.20))

    bootstrap_gains = []

    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)

        sampled_predictions = predictions[indices]
        sampled_true_ite = true_ite[indices]

        selected_indices = np.argsort(sampled_predictions)[-selected_count:]

        model_value = sampled_true_ite[selected_indices].mean()
        random_value = sampled_true_ite.mean()

        bootstrap_gains.append(model_value - random_value)

    point_selected = np.argsort(predictions)[-selected_count:]
    point_gain = true_ite[point_selected].mean() - true_ite.mean()

    lower, upper = np.percentile(
        bootstrap_gains,
        [2.5, 97.5],
    )

    return point_gain, lower, upper


def main():
    """Run bootstrap policy evaluation across five datasets."""

    seeds = [11, 22, 33, 44, 55]

    feature_columns = [
        "monthly_income",
        "outstanding_balance",
        "days_past_due",
        "prior_missed_payments",
        "credit_utilization",
    ]

    all_results = []

    for seed in seeds:
        data = generate_synthetic_bank_data(
            n_customers=10_000,
            random_state=seed,
        )

        X = data[feature_columns]
        treatment = data["treatment"]
        outcome = data["repaid_30d"]
        true_ite = data["true_ite"]

        (
            X_train,
            X_test,
            treatment_train,
            _,
            y_train,
            _,
            _,
            true_ite_test,
        ) = train_test_split(
            X,
            treatment,
            outcome,
            true_ite,
            test_size=0.30,
            random_state=seed,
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

        gain, lower, upper = bootstrap_policy_gain(
            predictions,
            true_ite_test,
            n_bootstrap=1000,
            random_state=seed,
        )

        all_results.append(
            {
                "seed": seed,
                "targeting_gain": gain,
                "ci_lower": lower,
                "ci_upper": upper,
                "ci_excludes_zero": lower > 0,
            }
        )

    results = pd.DataFrame(all_results)

    print("\nBOOTSTRAP TARGETING UNCERTAINTY")
    print("=" * 80)
    print(results.to_string(index=False))

    print("\nSUMMARY")
    print("-" * 80)
    print(
        "Datasets with positive lower confidence bound: "
        f"{results['ci_excludes_zero'].sum()} / {len(results)}"
    )
    print(f"Average targeting gain: {results['targeting_gain'].mean():.6f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
