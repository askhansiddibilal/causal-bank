"""Evaluate uplift-model robustness across scenarios and random seeds."""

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
RANDOM_SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 111]
N_CUSTOMERS = 10_000


def calculate_metrics(predicted, actual):
    """Calculate individual treatment-effect prediction metrics."""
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
    """Calculate the known assignment propensity for observational data."""
    financial_stress = (
        0.40 * data["days_past_due"] / 90
        + 0.30 * data["prior_missed_payments"] / 5
        + 0.30 * data["credit_utilization"]
    )

    return 1 / (1 + np.exp(-(-0.8 + 1.6 * financial_stress)))


def estimate_constant_baseline(
    training_data,
    scenario,
):
    """Estimate the constant ATE from training data."""
    treatment = training_data["treatment"].to_numpy()
    outcome = training_data["repaid_30d"].to_numpy()

    if scenario == "heterogeneous_assignment":
        propensity = calculate_propensity(training_data).to_numpy()

        estimate = np.mean(
            treatment * outcome / propensity
            - (1 - treatment) * outcome / (1 - propensity)
        )
    else:
        treatment_mean = outcome[treatment == 1].mean()
        control_mean = outcome[treatment == 0].mean()
        estimate = treatment_mean - control_mean

    return estimate


def evaluate_scenario(scenario, seed):
    """Evaluate both models on one scenario and one independent dataset."""
    data = generate_synthetic_bank_data(
        n_customers=N_CUSTOMERS,
        random_state=seed,
        scenario=scenario,
    )

    train_indices, remaining_indices = train_test_split(
        data.index,
        test_size=0.30,
        random_state=seed,
    )

    validation_indices, test_indices = train_test_split(
        remaining_indices,
        test_size=0.50,
        random_state=seed,
    )

    training_data = data.loc[train_indices]
    validation_data = data.loc[validation_indices]
    test_data = data.loc[test_indices]

    X_train = training_data[FEATURE_COLUMNS]
    X_validation = validation_data[FEATURE_COLUMNS]
    X_test = test_data[FEATURE_COLUMNS]

    treatment_train = training_data["treatment"]
    outcome_train = training_data["repaid_30d"]

    ite_validation = validation_data["true_ite"]
    ite_test = test_data["true_ite"]

    best_result = None

    # Select regularization using synthetic validation ground truth.
    for leaf_size in LEAF_SIZES:
        base_model = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=leaf_size,
            random_state=seed,
            n_jobs=-1,
        )

        model = TLearner(base_model=base_model)
        model.fit(X_train, treatment_train, outcome_train)

        validation_predictions = model.predict_uplift(X_validation)

        validation_mae, _, _ = calculate_metrics(
            validation_predictions,
            ite_validation,
        )

        if best_result is None or validation_mae < best_result["mae"]:
            best_result = {
                "leaf_size": leaf_size,
                "mae": validation_mae,
            }

    selected_leaf_size = best_result["leaf_size"]

    final_model = TLearner(
        base_model=RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=selected_leaf_size,
            random_state=seed,
            n_jobs=-1,
        )
    )

    final_model.fit(X_train, treatment_train, outcome_train)

    model_predictions = final_model.predict_uplift(X_test)

    model_mae, model_rmse, model_corr = calculate_metrics(
        model_predictions,
        ite_test,
    )

    baseline_ate = estimate_constant_baseline(
        training_data,
        scenario,
    )

    baseline_predictions = np.full(len(test_data), baseline_ate)

    baseline_mae, baseline_rmse, baseline_corr = calculate_metrics(
        baseline_predictions,
        ite_test,
    )

    return {
        "scenario": scenario,
        "seed": seed,
        "mean_true_ite": data["true_ite"].mean(),
        "true_ite_std": data["true_ite"].std(),
        "selected_leaf_size": selected_leaf_size,
        "model_mae": model_mae,
        "model_rmse": model_rmse,
        "model_correlation": model_corr,
        "baseline_ate": baseline_ate,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "baseline_correlation": baseline_corr,
        "model_wins_mae": model_mae < baseline_mae,
        "model_wins_rmse": model_rmse < baseline_rmse,
    }


def main():
    """Run the complete multi-seed scenario experiment."""
    results = []

    print("\nCAUSAL-BANK: MULTI-SEED SCENARIO ROBUSTNESS")
    print("=" * 75)
    print(f"Customers per dataset: {N_CUSTOMERS:,}")
    print(f"Independent seeds: {len(RANDOM_SEEDS)}")
    print(f"Scenarios: {len(VALID_SCENARIOS)}")
    print(f"Total evaluations: {len(RANDOM_SEEDS) * len(VALID_SCENARIOS)}")
    print("=" * 75)

    for scenario in sorted(VALID_SCENARIOS):
        print(f"\nSCENARIO: {scenario}")
        print("-" * 75)

        for seed in RANDOM_SEEDS:
            result = evaluate_scenario(scenario, seed)
            results.append(result)

            winner = "T-Learner" if result["model_wins_mae"] else "Constant baseline"

            print(
                f"Seed {seed:3d} | "
                f"Leaf {result['selected_leaf_size']:3d} | "
                f"Model MAE {result['model_mae']:.5f} | "
                f"Baseline MAE {result['baseline_mae']:.5f} | "
                f"Winner: {winner}"
            )

    results_df = pd.DataFrame(results)

    detailed_path = "research/scenario_multiseed_results.csv"
    results_df.to_csv(detailed_path, index=False)

    summary_df = (
        results_df.groupby("scenario")
        .agg(
            model_mae_mean=("model_mae", "mean"),
            model_mae_std=("model_mae", "std"),
            baseline_mae_mean=("baseline_mae", "mean"),
            baseline_mae_std=("baseline_mae", "std"),
            model_rmse_mean=("model_rmse", "mean"),
            model_rmse_std=("model_rmse", "std"),
            baseline_rmse_mean=("baseline_rmse", "mean"),
            baseline_rmse_std=("baseline_rmse", "std"),
            model_mae_wins=("model_wins_mae", "sum"),
            model_rmse_wins=("model_wins_rmse", "sum"),
            datasets=("seed", "count"),
        )
        .reset_index()
    )

    summary_path = "research/scenario_multiseed_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nFINAL MULTI-SEED SUMMARY")
    print("=" * 100)
    print(summary_df.to_string(index=False, float_format="%.5f"))

    print(f"\nDetailed results saved to: {detailed_path}")
    print(f"Summary results saved to:  {summary_path}")


if __name__ == "__main__":
    main()
