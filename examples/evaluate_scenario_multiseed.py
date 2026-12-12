"""Evaluate uplift-model robustness using DR policy-based model selection."""

import numpy as np
import pandas as pd
from scipy.stats import t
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
POLICY_FRACTION = 0.30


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


def calculate_propensity(data, scenario):
    """Return the known treatment-assignment propensity."""
    if scenario != "heterogeneous_assignment":
        return np.full(len(data), 0.5)

    financial_stress = (
        0.40 * data["days_past_due"].to_numpy() / 90
        + 0.30 * data["prior_missed_payments"].to_numpy() / 5
        + 0.30 * data["credit_utilization"].to_numpy()
    )

    return 1 / (1 + np.exp(-(-0.8 + 1.6 * financial_stress)))


def estimate_constant_baseline(training_data, scenario):
    """Estimate a constant treatment effect from observed training data."""
    treatment = training_data["treatment"].to_numpy()
    outcome = training_data["repaid_30d"].to_numpy()

    if scenario == "heterogeneous_assignment":
        propensity = calculate_propensity(training_data, scenario)

        estimate = np.mean(
            treatment * outcome / propensity
            - (1 - treatment) * outcome / (1 - propensity)
        )
    else:
        treatment_mean = outcome[treatment == 1].mean()
        control_mean = outcome[treatment == 0].mean()
        estimate = treatment_mean - control_mean

    return estimate


def calculate_dr_contributions(
    policy,
    potential_outcomes,
    treatment,
    outcome,
    propensity,
):
    """Calculate individual contributions to the DR policy-value estimator."""
    mu_0 = potential_outcomes["mu_0"].to_numpy()
    mu_1 = potential_outcomes["mu_1"].to_numpy()

    treatment = np.asarray(treatment)
    outcome = np.asarray(outcome)
    propensity = np.asarray(propensity)
    policy = np.asarray(policy)

    if not (
        len(policy)
        == len(mu_0)
        == len(mu_1)
        == len(treatment)
        == len(outcome)
        == len(propensity)
    ):
        raise ValueError("All policy-value inputs must have matching lengths.")

    if not np.all(np.isfinite(propensity)):
        raise ValueError("Propensity scores must be finite.")

    if np.any((propensity <= 0) | (propensity >= 1)):
        raise ValueError("Propensity scores must be strictly between 0 and 1.")

    if not np.all(np.isin(policy, [0, 1])):
        raise ValueError("Policy decisions must be binary.")

    treated_value = mu_1 + (treatment / propensity) * (outcome - mu_1)

    control_value = mu_0 + ((1 - treatment) / (1 - propensity)) * (outcome - mu_0)

    return policy * treated_value + (1 - policy) * control_value


def calculate_dr_policy_value(
    policy,
    potential_outcomes,
    treatment,
    outcome,
    propensity,
):
    """Estimate policy value using a doubly robust estimator."""
    contributions = calculate_dr_contributions(
        policy=policy,
        potential_outcomes=potential_outcomes,
        treatment=treatment,
        outcome=outcome,
        propensity=propensity,
    )

    return contributions.mean()


def calculate_dr_policy_value_stats(
    policy,
    potential_outcomes,
    treatment,
    outcome,
    propensity,
):
    """Calculate DR policy value, standard error and 95% confidence interval."""
    contributions = calculate_dr_contributions(
        policy=policy,
        potential_outcomes=potential_outcomes,
        treatment=treatment,
        outcome=outcome,
        propensity=propensity,
    )

    estimate = contributions.mean()
    standard_error = contributions.std(ddof=1) / np.sqrt(len(contributions))

    return {
        "value": estimate,
        "standard_error": standard_error,
        "ci_lower": estimate - 1.96 * standard_error,
        "ci_upper": estimate + 1.96 * standard_error,
    }


def calculate_paired_policy_difference_stats(
    policy_a,
    policy_b,
    potential_outcomes,
    treatment,
    outcome,
    propensity,
):
    """Calculate paired DR value difference and its 95% confidence interval.

    A positive difference means policy A has greater estimated value than
    policy B. Pairing is performed at the individual test-customer level.
    """
    contributions_a = calculate_dr_contributions(
        policy=policy_a,
        potential_outcomes=potential_outcomes,
        treatment=treatment,
        outcome=outcome,
        propensity=propensity,
    )

    contributions_b = calculate_dr_contributions(
        policy=policy_b,
        potential_outcomes=potential_outcomes,
        treatment=treatment,
        outcome=outcome,
        propensity=propensity,
    )

    paired_differences = contributions_a - contributions_b

    estimate = paired_differences.mean()
    standard_error = paired_differences.std(ddof=1) / np.sqrt(len(paired_differences))

    return {
        "value_difference": estimate,
        "standard_error": standard_error,
        "ci_lower": estimate - 1.96 * standard_error,
        "ci_upper": estimate + 1.96 * standard_error,
    }


def create_targeting_policy(predictions):
    """Target the customers with the highest predicted uplift."""
    predictions = np.asarray(predictions)

    number_to_target = max(
        1,
        int(np.ceil(POLICY_FRACTION * len(predictions))),
    )

    policy = np.zeros(len(predictions), dtype=int)

    targeted_indices = np.argsort(predictions)[-number_to_target:]
    policy[targeted_indices] = 1

    return policy


def create_random_policy(n_customers, seed):
    """Create a reproducible random-targeting policy."""
    number_to_target = max(
        1,
        int(np.ceil(POLICY_FRACTION * n_customers)),
    )

    rng = np.random.default_rng(seed)

    policy = np.zeros(n_customers, dtype=int)
    targeted_indices = rng.choice(
        n_customers,
        size=number_to_target,
        replace=False,
    )

    policy[targeted_indices] = 1

    return policy


def evaluate_scenario(scenario, seed):
    """Evaluate models using independent training, validation and test data."""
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

    treatment_train = training_data["treatment"]
    outcome_train = training_data["repaid_30d"]

    validation_propensity = calculate_propensity(
        validation_data,
        scenario,
    )

    best_result = None

    # Select regularization using observed validation policy value.
    # Synthetic true_ite is deliberately excluded from this process.
    for leaf_size in LEAF_SIZES:
        base_model = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=leaf_size,
            random_state=seed,
            n_jobs=-1,
        )

        model = TLearner(base_model=base_model)
        model.fit(X_train, treatment_train, outcome_train)

        potential_outcomes = model.predict_potential_outcomes(X_validation)

        validation_uplift = potential_outcomes["mu_1"] - potential_outcomes["mu_0"]

        policy = create_targeting_policy(validation_uplift)

        validation_policy_value = calculate_dr_policy_value(
            policy=policy,
            potential_outcomes=potential_outcomes,
            treatment=validation_data["treatment"],
            outcome=validation_data["repaid_30d"],
            propensity=validation_propensity,
        )

        if best_result is None or validation_policy_value > best_result["policy_value"]:
            best_result = {
                "leaf_size": leaf_size,
                "policy_value": validation_policy_value,
            }

    selected_leaf_size = best_result["leaf_size"]

    # Refit using training and validation data.
    development_data = pd.concat([training_data, validation_data])

    final_model = TLearner(
        base_model=RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=selected_leaf_size,
            random_state=seed,
            n_jobs=-1,
        )
    )

    final_model.fit(
        development_data[FEATURE_COLUMNS],
        development_data["treatment"],
        development_data["repaid_30d"],
    )

    # The test set is used only for final evaluation.
    X_test = test_data[FEATURE_COLUMNS]

    test_potential_outcomes = final_model.predict_potential_outcomes(X_test)
    model_predictions = (
        test_potential_outcomes["mu_1"] - test_potential_outcomes["mu_0"]
    )

    model_mae, model_rmse, model_corr = calculate_metrics(
        model_predictions,
        test_data["true_ite"],
    )

    baseline_ate = estimate_constant_baseline(
        development_data,
        scenario,
    )

    baseline_predictions = np.full(
        len(test_data),
        baseline_ate,
    )

    baseline_mae, baseline_rmse, baseline_corr = calculate_metrics(
        baseline_predictions,
        test_data["true_ite"],
    )

    # Evaluate all policies on exactly the same untouched test observations.
    test_propensity = calculate_propensity(test_data, scenario)

    model_policy = create_targeting_policy(model_predictions)

    random_policy = create_random_policy(
        n_customers=len(test_data),
        seed=seed + 1_000_003,
    )

    treat_none_policy = np.zeros(len(test_data), dtype=int)
    treat_all_policy = np.ones(len(test_data), dtype=int)

    test_policies = {
        "model": model_policy,
        "random": random_policy,
        "treat_none": treat_none_policy,
        "treat_all": treat_all_policy,
    }

    policy_results = {}

    for policy_name, policy in test_policies.items():
        policy_results[policy_name] = calculate_dr_policy_value_stats(
            policy=policy,
            potential_outcomes=test_potential_outcomes,
            treatment=test_data["treatment"],
            outcome=test_data["repaid_30d"],
            propensity=test_propensity,
        )

    # Paired comparisons use customer-level differences on the same test set.
    paired_comparisons = {
        "vs_random": random_policy,
        "vs_none": treat_none_policy,
        "vs_all": treat_all_policy,
    }

    paired_results = {}

    for comparison_name, comparison_policy in paired_comparisons.items():
        paired_results[comparison_name] = calculate_paired_policy_difference_stats(
            policy_a=model_policy,
            policy_b=comparison_policy,
            potential_outcomes=test_potential_outcomes,
            treatment=test_data["treatment"],
            outcome=test_data["repaid_30d"],
            propensity=test_propensity,
        )

    model_test_value = policy_results["model"]["value"]
    random_test_value = policy_results["random"]["value"]
    no_treatment_value = policy_results["treat_none"]["value"]

    result = {
        "scenario": scenario,
        "seed": seed,
        "mean_true_ite": data["true_ite"].mean(),
        "true_ite_std": data["true_ite"].std(),
        "selected_leaf_size": selected_leaf_size,
        "selection_method": "doubly_robust_policy_value",
        "validation_policy_value": best_result["policy_value"],
        "model_mae": model_mae,
        "model_rmse": model_rmse,
        "model_correlation": model_corr,
        "baseline_ate": baseline_ate,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "baseline_correlation": baseline_corr,
        "model_wins_mae": model_mae < baseline_mae,
        "model_wins_rmse": model_rmse < baseline_rmse,
        "test_policy_model_value": model_test_value,
        "test_policy_model_se": policy_results["model"]["standard_error"],
        "test_policy_model_ci_lower": policy_results["model"]["ci_lower"],
        "test_policy_model_ci_upper": policy_results["model"]["ci_upper"],
        "test_policy_random_value": random_test_value,
        "test_policy_random_se": policy_results["random"]["standard_error"],
        "test_policy_random_ci_lower": policy_results["random"]["ci_lower"],
        "test_policy_random_ci_upper": policy_results["random"]["ci_upper"],
        "test_policy_treat_none_value": no_treatment_value,
        "test_policy_treat_none_se": policy_results["treat_none"]["standard_error"],
        "test_policy_treat_none_ci_lower": policy_results["treat_none"]["ci_lower"],
        "test_policy_treat_none_ci_upper": policy_results["treat_none"]["ci_upper"],
        "test_policy_treat_all_value": policy_results["treat_all"]["value"],
        "test_policy_treat_all_se": policy_results["treat_all"]["standard_error"],
        "test_policy_treat_all_ci_lower": policy_results["treat_all"]["ci_lower"],
        "test_policy_treat_all_ci_upper": policy_results["treat_all"]["ci_upper"],
        "test_policy_model_gain_vs_none": model_test_value - no_treatment_value,
        "test_policy_model_gain_vs_random": (model_test_value - random_test_value),
        "test_policy_model_wins_random": model_test_value > random_test_value,
    }

    for comparison_name, comparison_result in paired_results.items():
        result[f"paired_gain_{comparison_name}"] = comparison_result["value_difference"]
        result[f"paired_se_{comparison_name}"] = comparison_result["standard_error"]
        result[f"paired_ci_lower_{comparison_name}"] = comparison_result["ci_lower"]
        result[f"paired_ci_upper_{comparison_name}"] = comparison_result["ci_upper"]
        result[f"paired_ci_positive_{comparison_name}"] = (
            comparison_result["ci_lower"] > 0
        )
        result[f"paired_ci_negative_{comparison_name}"] = (
            comparison_result["ci_upper"] < 0
        )

    return result


def add_cross_seed_confidence_intervals(results_df, summary_df):
    """Add 95% Student-t confidence intervals across independent seeds."""
    for comparison in ("random", "none", "all"):
        column = f"paired_gain_vs_{comparison}"

        seed_stats = results_df.groupby("scenario")[column].agg(
            ["mean", "std", "count"]
        )

        standard_error = seed_stats["std"] / np.sqrt(seed_stats["count"])

        critical_value = t.ppf(
            0.975,
            df=seed_stats["count"] - 1,
        )

        confidence_intervals = pd.DataFrame(
            {
                f"{column}_cross_seed_se": standard_error,
                f"{column}_cross_seed_ci_lower": (
                    seed_stats["mean"] - critical_value * standard_error
                ),
                f"{column}_cross_seed_ci_upper": (
                    seed_stats["mean"] + critical_value * standard_error
                ),
            },
            index=seed_stats.index,
        ).reset_index()

        summary_df = summary_df.merge(
            confidence_intervals,
            on="scenario",
            how="left",
            validate="one_to_one",
        )

    return summary_df


def main():
    """Run the complete multi-seed scenario experiment."""
    results = []

    print("\nCAUSAL-BANK: DR-SELECTED MULTI-SEED ROBUSTNESS")
    print("=" * 80)
    print(f"Customers per dataset: {N_CUSTOMERS:,}")
    print(f"Independent seeds: {len(RANDOM_SEEDS)}")
    print(f"Scenarios: {len(VALID_SCENARIOS)}")
    print(f"Total evaluations: {len(RANDOM_SEEDS) * len(VALID_SCENARIOS)}")
    print(f"Policy targeting fraction: {POLICY_FRACTION:.0%}")
    print("=" * 80)

    for scenario in sorted(VALID_SCENARIOS):
        print(f"\nSCENARIO: {scenario}")
        print("-" * 80)

        for seed in RANDOM_SEEDS:
            result = evaluate_scenario(scenario, seed)
            results.append(result)

            winner = "T-Learner" if result["model_wins_mae"] else "Constant baseline"

            print(
                f"Seed {seed:3d} | "
                f"Leaf {result['selected_leaf_size']:3d} | "
                f"Validation DR {result['validation_policy_value']:.5f} | "
                f"Test model {result['test_policy_model_value']:.5f} | "
                f"Test random {result['test_policy_random_value']:.5f} | "
                f"Paired gain {result['paired_gain_vs_random']:.5f} | "
                f"Model MAE {result['model_mae']:.5f} | "
                f"Baseline MAE {result['baseline_mae']:.5f} | "
                f"Winner: {winner}"
            )

    results_df = pd.DataFrame(results)

    detailed_path = "research/scenario_multiseed_dr_selection_results.csv"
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
            validation_policy_value_mean=("validation_policy_value", "mean"),
            validation_policy_value_std=("validation_policy_value", "std"),
            test_model_policy_value_mean=("test_policy_model_value", "mean"),
            test_model_policy_value_std=("test_policy_model_value", "std"),
            test_random_policy_value_mean=("test_policy_random_value", "mean"),
            test_random_policy_value_std=("test_policy_random_value", "std"),
            test_treat_none_value_mean=("test_policy_treat_none_value", "mean"),
            test_treat_all_value_mean=("test_policy_treat_all_value", "mean"),
            test_model_gain_vs_none_mean=("test_policy_model_gain_vs_none", "mean"),
            test_model_gain_vs_random_mean=(
                "test_policy_model_gain_vs_random",
                "mean",
            ),
            paired_gain_vs_random_mean=("paired_gain_vs_random", "mean"),
            paired_gain_vs_random_std=("paired_gain_vs_random", "std"),
            paired_gain_vs_none_mean=("paired_gain_vs_none", "mean"),
            paired_gain_vs_none_std=("paired_gain_vs_none", "std"),
            paired_gain_vs_all_mean=("paired_gain_vs_all", "mean"),
            paired_gain_vs_all_std=("paired_gain_vs_all", "std"),
            paired_ci_positive_vs_random=("paired_ci_positive_vs_random", "sum"),
            paired_ci_negative_vs_random=("paired_ci_negative_vs_random", "sum"),
            paired_ci_positive_vs_none=("paired_ci_positive_vs_none", "sum"),
            paired_ci_negative_vs_none=("paired_ci_negative_vs_none", "sum"),
            paired_ci_positive_vs_all=("paired_ci_positive_vs_all", "sum"),
            paired_ci_negative_vs_all=("paired_ci_negative_vs_all", "sum"),
            model_mae_wins=("model_wins_mae", "sum"),
            model_rmse_wins=("model_wins_rmse", "sum"),
            model_policy_wins_random=("test_policy_model_wins_random", "sum"),
            datasets=("seed", "count"),
        )
        .reset_index()
    )

    summary_df = add_cross_seed_confidence_intervals(
        results_df,
        summary_df,
    )

    summary_path = "research/scenario_multiseed_dr_selection_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nFINAL DR-SELECTED MULTI-SEED SUMMARY")
    print("=" * 180)
    print(summary_df.to_string(index=False, float_format="%.5f"))

    print(f"\nDetailed results saved to: {detailed_path}")
    print(f"Summary results saved to:  {summary_path}")


if __name__ == "__main__":
    main()
