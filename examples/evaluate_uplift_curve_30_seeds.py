"""Evaluate T-Learner uplift performance across 30 datasets."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from causalbank.data.synthetic import generate_synthetic_bank_data
from causalbank.uplift.t_learner import TLearner


def calculate_gain_curve(
    treatment,
    outcome,
    ranking_score,
    propensity=0.5,
):
    """Calculate inverse-propensity-weighted cumulative gain."""

    treatment = np.asarray(treatment)
    outcome = np.asarray(outcome)
    ranking_score = np.asarray(ranking_score)

    if not (len(treatment) == len(outcome) == len(ranking_score)):
        raise ValueError("Input arrays must have equal lengths.")

    if len(treatment) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    if not 0 < propensity < 1:
        raise ValueError("Propensity must be between 0 and 1.")

    order = np.argsort(ranking_score)[::-1]

    sorted_treatment = treatment[order]
    sorted_outcome = outcome[order]

    contributions = sorted_treatment * sorted_outcome / propensity - (
        1 - sorted_treatment
    ) * sorted_outcome / (1 - propensity)

    fractions = np.arange(1, len(treatment) + 1) / len(treatment)
    cumulative_gain = np.cumsum(contributions) / len(treatment)

    fractions = np.insert(fractions, 0, 0.0)
    cumulative_gain = np.insert(cumulative_gain, 0, 0.0)

    return fractions, cumulative_gain


def calculate_auuc(fractions, gain):
    """Calculate area under the cumulative gain curve."""

    return float(np.trapezoid(gain, fractions))


def calculate_qini(fractions, gain):
    """Calculate area above the random-targeting diagonal."""

    random_baseline = fractions * gain[-1]

    return float(np.trapezoid(gain - random_baseline, fractions))


def bootstrap_mean_ci(values, n_bootstrap=10_000, random_state=42):
    """Calculate a percentile bootstrap CI for a sample mean."""

    values = np.asarray(values)
    rng = np.random.default_rng(random_state)

    indices = rng.integers(
        0,
        len(values),
        size=(n_bootstrap, len(values)),
    )

    bootstrap_means = values[indices].mean(axis=1)

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5],
    )

    return float(lower), float(upper)


def main():
    """Run the 30-dataset uplift stability experiment."""

    seeds = list(range(11, 41))
    n_random_rankings = 20
    propensity = 0.5

    feature_columns = [
        "monthly_income",
        "outstanding_balance",
        "days_past_due",
        "prior_missed_payments",
        "credit_utilization",
    ]

    common_fractions = np.linspace(0, 1, 3001)

    results = []
    model_curves = []
    random_curves = []
    oracle_curves = []

    for dataset_number, seed in enumerate(seeds, start=1):
        print(
            f"\nDataset {dataset_number}/{len(seeds)} (seed {seed})",
            flush=True,
        )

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
            treatment_test,
            y_train,
            y_test,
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

        model.fit(
            X_train,
            treatment_train,
            y_train,
        )

        predicted_uplift = model.predict_uplift(X_test)

        model_fraction, model_gain = calculate_gain_curve(
            treatment_test,
            y_test,
            predicted_uplift,
            propensity,
        )

        oracle_fraction, oracle_gain = calculate_gain_curve(
            treatment_test,
            y_test,
            true_ite_test,
            propensity,
        )

        model_auuc = calculate_auuc(
            model_fraction,
            model_gain,
        )

        model_qini = calculate_qini(
            model_fraction,
            model_gain,
        )

        oracle_auuc = calculate_auuc(
            oracle_fraction,
            oracle_gain,
        )

        oracle_qini = calculate_qini(
            oracle_fraction,
            oracle_gain,
        )

        # Evaluate 20 independent random rankings per dataset.
        random_auuc_values = []
        random_qini_values = []
        current_random_curves = []

        for ranking_number in range(n_random_rankings):
            random_scores = np.random.default_rng(seed * 1000 + ranking_number).random(
                len(X_test)
            )

            random_fraction, random_gain = calculate_gain_curve(
                treatment_test,
                y_test,
                random_scores,
                propensity,
            )

            random_auuc_values.append(calculate_auuc(random_fraction, random_gain))

            random_qini_values.append(calculate_qini(random_fraction, random_gain))

            current_random_curves.append(
                np.interp(
                    common_fractions,
                    random_fraction,
                    random_gain,
                )
            )

        mean_random_auuc = float(np.mean(random_auuc_values))
        mean_random_qini = float(np.mean(random_qini_values))

        results.append(
            {
                "seed": seed,
                "model_auuc": model_auuc,
                "random_auuc": mean_random_auuc,
                "oracle_auuc": oracle_auuc,
                "auuc_difference": model_auuc - mean_random_auuc,
                "model_qini": model_qini,
                "random_qini": mean_random_qini,
                "oracle_qini": oracle_qini,
                "qini_difference": model_qini - mean_random_qini,
            }
        )

        model_curves.append(
            np.interp(
                common_fractions,
                model_fraction,
                model_gain,
            )
        )

        random_curves.append(np.mean(current_random_curves, axis=0))

        oracle_curves.append(
            np.interp(
                common_fractions,
                oracle_fraction,
                oracle_gain,
            )
        )

    results_df = pd.DataFrame(results)

    print("\n30-DATASET RESULTS")
    print("=" * 110)
    print(
        results_df.to_string(
            index=False,
            float_format="%.6f",
        )
    )

    print("\nMEAN ± STANDARD DEVIATION")
    print("-" * 110)

    metrics = [
        "model_auuc",
        "random_auuc",
        "oracle_auuc",
        "model_qini",
        "random_qini",
        "oracle_qini",
        "auuc_difference",
        "qini_difference",
    ]

    for metric in metrics:
        mean_value = results_df[metric].mean()
        std_value = results_df[metric].std(ddof=1)

        print(f"{metric:20s}: {mean_value:.6f} ± {std_value:.6f}")

    print("\nPAIRED MODEL-VERSUS-RANDOM ANALYSIS")
    print("-" * 110)

    auuc_differences = results_df["auuc_difference"].to_numpy()
    qini_differences = results_df["qini_difference"].to_numpy()

    auuc_ci = bootstrap_mean_ci(
        auuc_differences,
        random_state=42,
    )

    qini_ci = bootstrap_mean_ci(
        qini_differences,
        random_state=43,
    )

    print(f"AUUC mean difference: {auuc_differences.mean():.6f}")
    print(f"AUUC 95% bootstrap CI: [{auuc_ci[0]:.6f}, {auuc_ci[1]:.6f}]")

    print(f"Qini mean difference: {qini_differences.mean():.6f}")
    print(f"Qini 95% bootstrap CI: [{qini_ci[0]:.6f}, {qini_ci[1]:.6f}]")

    print(
        f"Datasets where model AUUC beats random: "
        f"{(auuc_differences > 0).sum()}/{len(seeds)}"
    )

    print(
        f"Datasets where model Qini beats random: "
        f"{(qini_differences > 0).sum()}/{len(seeds)}"
    )

    print("=" * 110)

    # Save detailed numerical results.
    results_df.to_csv(
        "research/uplift_curve_30_seed_results.csv",
        index=False,
    )

    # Plot average gain curves across all datasets.
    plt.figure(figsize=(10, 6))

    plt.plot(
        common_fractions,
        np.mean(model_curves, axis=0),
        label="T-Learner",
    )

    plt.plot(
        common_fractions,
        np.mean(random_curves, axis=0),
        label="Average random targeting",
        linestyle="--",
    )

    plt.plot(
        common_fractions,
        np.mean(oracle_curves, axis=0),
        label="Oracle (true ITE)",
        linestyle=":",
    )

    plt.xlabel("Fraction of customers targeted")
    plt.ylabel("Mean cumulative incremental gain per customer")
    plt.title("CAUSAL-BANK: Uplift Evaluation Across 30 Datasets")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "research/uplift_curve_30_seeds.png",
        dpi=300,
    )

    print("\nSaved results to:")
    print("research/uplift_curve_30_seed_results.csv")
    print("research/uplift_curve_30_seeds.png")


if __name__ == "__main__":
    main()
