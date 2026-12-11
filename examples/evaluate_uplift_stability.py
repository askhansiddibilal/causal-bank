"""Test T-Learner policy performance across independent datasets."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from causalbank.data.synthetic import generate_synthetic_bank_data
from causalbank.uplift.t_learner import TLearner


def main():
    """Evaluate uplift performance across five random seeds."""

    seeds = [11, 22, 33, 44, 55]
    experiment_results = []

    feature_columns = [
        "monthly_income",
        "outstanding_balance",
        "days_past_due",
        "prior_missed_payments",
        "credit_utilization",
    ]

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

        predicted_ite = np.asarray(model.predict_uplift(X_test))
        actual_ite = np.asarray(true_ite_test)

        random_value = actual_ite.mean()

        count = max(1, int(len(actual_ite) * 0.20))

        model_indices = np.argsort(predicted_ite)[-count:]
        oracle_indices = np.argsort(actual_ite)[-count:]

        model_value = actual_ite[model_indices].mean()
        oracle_value = actual_ite[oracle_indices].mean()

        model_gain = model_value - random_value
        oracle_gain = oracle_value - random_value

        efficiency = model_gain / oracle_gain if oracle_gain > 0 else np.nan

        mae = np.mean(np.abs(predicted_ite - actual_ite))
        correlation = np.corrcoef(
            predicted_ite,
            actual_ite,
        )[0, 1]

        experiment_results.append(
            {
                "seed": seed,
                "random_value": random_value,
                "model_value": model_value,
                "model_gain": model_gain,
                "oracle_gain": oracle_gain,
                "efficiency": efficiency,
                "ite_mae": mae,
                "correlation": correlation,
            }
        )

    results = pd.DataFrame(experiment_results)

    print("\nUPLIFT STABILITY EXPERIMENT")
    print("=" * 100)
    print(results.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\nAVERAGE PERFORMANCE ACROSS FIVE DATASETS")
    print("-" * 100)

    for metric in [
        "model_gain",
        "oracle_gain",
        "efficiency",
        "ite_mae",
        "correlation",
    ]:
        print(
            f"{metric:20s}: "
            f"{results[metric].mean():.5f} "
            f"+/- {results[metric].std(ddof=1):.5f}"
        )

    print("=" * 100)


if __name__ == "__main__":
    main()
