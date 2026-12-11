"""Compare T-Learner against a constant-effect baseline."""

import numpy as np
from sklearn.model_selection import train_test_split

from causalbank.data.synthetic import generate_synthetic_bank_data
from causalbank.uplift.t_learner import TLearner


def main():
    """Train and compare uplift models."""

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
        true_ite_train,
        true_ite_test,
    ) = train_test_split(
        X,
        treatment,
        outcome,
        true_ite,
        test_size=0.30,
        random_state=42,
    )

    # Train the T-Learner.
    model = TLearner()
    model.fit(X_train, treatment_train, y_train)

    predicted_ite = model.predict_uplift(X_test)

    # Estimate a constant ATE from training observations only.
    control_mean = y_train[treatment_train == 0].mean()
    treatment_mean = y_train[treatment_train == 1].mean()
    baseline_ate = treatment_mean - control_mean

    baseline_predictions = np.full(
        len(X_test),
        baseline_ate,
    )

    # Evaluate both approaches against held-out ground truth.
    t_learner_mae = np.mean(np.abs(predicted_ite - true_ite_test))
    t_learner_rmse = np.sqrt(np.mean((predicted_ite - true_ite_test) ** 2))

    baseline_mae = np.mean(np.abs(baseline_predictions - true_ite_test))
    baseline_rmse = np.sqrt(np.mean((baseline_predictions - true_ite_test) ** 2))

    correlation = np.corrcoef(
        predicted_ite,
        true_ite_test,
    )[0, 1]

    print("\nUPLIFT MODEL COMPARISON")
    print("=" * 48)
    print(f"Training customers: {len(X_train)}")
    print(f"Testing customers:  {len(X_test)}")
    print(f"Constant ATE:       {baseline_ate:.6f}")
    print("-" * 48)
    print("CONSTANT-EFFECT BASELINE")
    print(f"ITE MAE:            {baseline_mae:.6f}")
    print(f"ITE RMSE:           {baseline_rmse:.6f}")
    print("-" * 48)
    print("T-LEARNER")
    print(f"ITE MAE:            {t_learner_mae:.6f}")
    print(f"ITE RMSE:           {t_learner_rmse:.6f}")
    print(f"ITE correlation:    {correlation:.6f}")
    print("=" * 48)


if __name__ == "__main__":
    main()
