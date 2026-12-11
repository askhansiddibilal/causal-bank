"""Evaluate T-Learner across alternative synthetic data scenarios."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from causalbank.data.synthetic import (
    VALID_SCENARIOS,
    generate_synthetic_bank_data,
)
from causalbank.uplift.t_learner import TLearner

FEATURE_COLUMNS = [
    "monthly_income",
    "outstanding_balance",
    "days_past_due",
    "prior_missed_payments",
    "credit_utilization",
]

LEAF_SIZES = [20, 50, 100, 200]
RANDOM_STATE = 42


def calculate_metrics(predicted, actual):
    """Calculate individual treatment effect prediction metrics."""
    predicted = np.asarray(predicted)
    actual = np.asarray(actual)

    mae = np.mean(np.abs(predicted - actual))
    rmse = np.sqrt(np.mean((predicted - actual) ** 2))

    if np.std(predicted) == 0 or np.std(actual) == 0:
        correlation = np.nan
    else:
        correlation = np.corrcoef(predicted, actual)[0, 1]

    return mae, rmse, correlation


def calculate_propensity(data):
    """Calculate the known assignment propensity for each scenario."""
    if "financial_stress" in data.columns:
        raise ValueError(
            "This function expects the original financial feature columns."
        )

    financial_stress = (
        0.40 * data["days_past_due"] / 90
        + 0.30 * data["prior_missed_payments"] / 5
        + 0.30 * data["credit_utilization"]
    )

    return 1 / (1 + np.exp(-(-0.8 + 1.6 * financial_stress)))


def estimate_constant_baseline(
    treatment,
    outcome,
    scenario,
    data,
):
    """Estimate a constant ATE using the known assignment mechanism."""
    treatment = np.asarray(treatment)
    outcome = np.asarray(outcome)

    if scenario == "heterogeneous_assignment":
        propensity = calculate_propensity(data)

        estimate = np.mean(
            treatment * outcome / propensity
            - (1 - treatment) * outcome / (1 - propensity)
        )
    else:
        treatment_mean = outcome[treatment == 1].mean()
        control_mean = outcome[treatment == 0].mean()
        estimate = treatment_mean - control_mean

    return estimate


def evaluate_scenario(scenario):
    """Train, tune, and evaluate models for one synthetic scenario."""
    data = generate_synthetic_bank_data(
        n_customers=10_000,
        random_state=RANDOM_STATE,
        scenario=scenario,
    )

    X = data[FEATURE_COLUMNS]
    treatment = data["treatment"]
    outcome = data["repaid_30d"]
    true_ite = data["true_ite"]

    (
        X_train,
        X_remaining,
        treatment_train,
        _,
        outcome_train,
        _,
        _,
        _,
    ) = train_test_split(
        X,
        treatment,
        outcome,
        true_ite,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    X_validation, X_test = train_test_split(
        X_remaining,
        test_size=0.50,
        random_state=RANDOM_STATE,
    )

    ite_validation = true_ite.loc[X_validation.index]
    ite_test = true_ite.loc[X_test.index]
    best_result = None

    for leaf_size in LEAF_SIZES:
        base_model = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=leaf_size,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        model = TLearner(base_model=base_model)
        model.fit(X_train, treatment_train, outcome_train)

        predictions = model.predict_uplift(X_validation)
        mae, rmse, correlation = calculate_metrics(
            predictions,
            ite_validation,
        )

        if best_result is None or mae < best_result["validation_mae"]:
            best_result = {
                "leaf_size": leaf_size,
                "validation_mae": mae,
                "validation_rmse": rmse,
                "validation_correlation": correlation,
            }

    best_leaf_size = best_result["leaf_size"]

    final_model = TLearner(
        base_model=RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=best_leaf_size,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )

    final_model.fit(X_train, treatment_train, outcome_train)

    test_predictions = final_model.predict_uplift(X_test)

    model_mae, model_rmse, model_corr = calculate_metrics(
        test_predictions,
        ite_test,
    )

    training_data = data.loc[X_train.index]

    baseline_ate = estimate_constant_baseline(
        treatment_train,
        outcome_train,
        scenario,
        training_data,
    )

    baseline_predictions = np.full(len(X_test), baseline_ate)

    baseline_mae, baseline_rmse, baseline_corr = calculate_metrics(
        baseline_predictions,
        ite_test,
    )

    return {
        "scenario": scenario,
        "mean_true_ite": true_ite.mean(),
        "true_ite_std": true_ite.std(),
        "selected_leaf_size": best_leaf_size,
        "model_mae": model_mae,
        "model_rmse": model_rmse,
        "model_correlation": model_corr,
        "baseline_ate": baseline_ate,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "baseline_correlation": baseline_corr,
        "test_customers": len(X_test),
    }


def main():
    """Run the scenario robustness experiment."""
    results = []

    print("\nCAUSAL-BANK: SCENARIO ROBUSTNESS EXPERIMENT")
    print("=" * 85)

    for scenario in sorted(VALID_SCENARIOS):
        print(f"\nEvaluating scenario: {scenario}")

        result = evaluate_scenario(scenario)
        results.append(result)

        print(f"Selected leaf size: {result['selected_leaf_size']}")
        print(f"Mean true ITE:      {result['mean_true_ite']:.6f}")
        print(f"True ITE std:       {result['true_ite_std']:.6f}")
        print(
            f"T-Learner MAE:      {result['model_mae']:.6f} | "
            f"RMSE: {result['model_rmse']:.6f}"
        )
        print(
            f"Constant MAE:       {result['baseline_mae']:.6f} | "
            f"RMSE: {result['baseline_rmse']:.6f}"
        )

    results_df = pd.DataFrame(results)

    output_path = "research/scenario_robustness_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\nFINAL COMPARISON")
    print("=" * 85)
    print(
        results_df[
            [
                "scenario",
                "selected_leaf_size",
                "model_mae",
                "baseline_mae",
                "model_rmse",
                "baseline_rmse",
            ]
        ].to_string(index=False)
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
