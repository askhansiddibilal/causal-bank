"""Compare T-Learner regularization settings."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from causalbank.data.synthetic import generate_synthetic_bank_data
from causalbank.uplift.t_learner import TLearner


def calculate_metrics(predicted, actual):
    """Calculate individual treatment effect prediction metrics."""

    mae = np.mean(np.abs(predicted - actual))
    rmse = np.sqrt(np.mean((predicted - actual) ** 2))
    correlation = np.corrcoef(predicted, actual)[0, 1]

    return mae, rmse, correlation


def main():
    """Compare regularization settings on separate data splits."""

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
        X_validation,
        X_test,
        _,
        _,
        _,
        _,
        ite_validation,
        ite_test,
    ) = train_test_split(
        X_remaining,
        treatment.iloc[X_remaining.index],
        outcome.iloc[X_remaining.index],
        true_ite.iloc[X_remaining.index],
        test_size=0.50,
        random_state=42,
    )

    leaf_sizes = [20, 50, 100, 200]
    results = []

    print("\nT-LEARNER REGULARIZATION EXPERIMENT")
    print("=" * 65)

    for leaf_size in leaf_sizes:
        base_model = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=leaf_size,
            random_state=42,
            n_jobs=-1,
        )

        model = TLearner(base_model=base_model)
        model.fit(X_train, treatment_train, y_train)

        validation_predictions = model.predict_uplift(X_validation)

        validation_mae, validation_rmse, validation_corr = calculate_metrics(
            validation_predictions,
            ite_validation,
        )

        results.append(
            {
                "leaf_size": leaf_size,
                "validation_mae": validation_mae,
                "validation_rmse": validation_rmse,
                "validation_corr": validation_corr,
            }
        )

        print(
            f"Leaf size {leaf_size:3d} | "
            f"Validation MAE: {validation_mae:.6f} | "
            f"RMSE: {validation_rmse:.6f} | "
            f"Correlation: {validation_corr:.6f}"
        )

    best_result = min(
        results,
        key=lambda result: result["validation_mae"],
    )

    best_leaf_size = best_result["leaf_size"]

    print("\nSELECTED MODEL")
    print("-" * 65)
    print(f"Selected minimum leaf size: {best_leaf_size}")

    final_model = TLearner(
        base_model=RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=best_leaf_size,
            random_state=42,
            n_jobs=-1,
        )
    )

    final_model.fit(X_train, treatment_train, y_train)

    test_predictions = final_model.predict_uplift(X_test)

    test_mae, test_rmse, test_corr = calculate_metrics(
        test_predictions,
        ite_test,
    )
    # Constant-effect baseline estimated from training data only.
    control_mean = y_train[treatment_train == 0].mean()
    treatment_mean = y_train[treatment_train == 1].mean()
    baseline_ate = treatment_mean - control_mean

    baseline_predictions = np.full(
        len(X_test),
        baseline_ate,
    )

    baseline_mae, baseline_rmse, baseline_corr = calculate_metrics(
        baseline_predictions,
        ite_test,
    )

    print("\nCONSTANT-EFFECT BASELINE")
    print("-" * 65)
    print(f"Baseline ATE:   {baseline_ate:.6f}")
    print(f"Test MAE:       {baseline_mae:.6f}")
    print(f"Test RMSE:      {baseline_rmse:.6f}")

    print("\nFINAL HELD-OUT TEST RESULTS")
    print("-" * 65)
    print(f"Test MAE:       {test_mae:.6f}")
    print(f"Test RMSE:      {test_rmse:.6f}")
    print(f"Test correlation: {test_corr:.6f}")
    print("=" * 65)


if __name__ == "__main__":
    main()
