"""Evaluate uplift curves across five independent synthetic datasets."""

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
    """Calculate an inverse-propensity-weighted cumulative gain curve."""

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


def main():
    """Run uplift curve stability evaluation across five datasets."""

    seeds = [11, 22, 33, 44, 55]

    feature_columns = [
        "monthly_income",
        "outstanding_balance",
        "days_past_due",
        "prior_missed_payments",
        "credit_utilization",
    ]

    propensity = 0.5
    all_results = []

    mean_curves = {
        "model": [],
        "random": [],
        "oracle": [],
    }

    common_fractions = np.linspace(0, 1, 3001)

    for seed in seeds:
        print(f"\nEvaluating dataset with seed {seed}...")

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

        random_scores = np.random.default_rng(seed).random(len(X_test))

        model_fraction, model_gain = calculate_gain_curve(
            treatment_test,
            y_test,
            predicted_uplift,
            propensity,
        )

        random_fraction, random_gain = calculate_gain_curve(
            treatment_test,
            y_test,
            random_scores,
            propensity,
        )

        oracle_fraction, oracle_gain = calculate_gain_curve(
            treatment_test,
            y_test,
            true_ite_test,
            propensity,
        )

        model_auuc = calculate_auuc(model_fraction, model_gain)
        random_auuc = calculate_auuc(random_fraction, random_gain)
        oracle_auuc = calculate_auuc(oracle_fraction, oracle_gain)

        model_qini = calculate_qini(model_fraction, model_gain)
        random_qini = calculate_qini(random_fraction, random_gain)
        oracle_qini = calculate_qini(oracle_fraction, oracle_gain)

        all_results.append(
            {
                "seed": seed,
                "model_auuc": model_auuc,
                "random_auuc": random_auuc,
                "oracle_auuc": oracle_auuc,
                "model_qini": model_qini,
                "random_qini": random_qini,
                "oracle_qini": oracle_qini,
            }
        )

        mean_curves["model"].append(
            np.interp(common_fractions, model_fraction, model_gain)
        )
        mean_curves["random"].append(
            np.interp(common_fractions, random_fraction, random_gain)
        )
        mean_curves["oracle"].append(
            np.interp(common_fractions, oracle_fraction, oracle_gain)
        )

    results = pd.DataFrame(all_results)

    print("\nMULTI-SEED UPLIFT CURVE RESULTS")
    print("=" * 100)
    print(results.to_string(index=False, float_format="%.6f"))

    metric_columns = [
        "model_auuc",
        "random_auuc",
        "oracle_auuc",
        "model_qini",
        "random_qini",
        "oracle_qini",
    ]

    print("\nSUMMARY: MEAN AND STANDARD DEVIATION")
    print("-" * 100)

    for metric in metric_columns:
        mean_value = results[metric].mean()
        std_value = results[metric].std(ddof=1)

        print(f"{metric:18s}: {mean_value:.6f} ± {std_value:.6f}")

    print("-" * 100)

    model_wins = (results["model_auuc"] > results["random_auuc"]).sum()

    print(f"Datasets where model AUUC beats random: {model_wins}/{len(seeds)}")

    model_qini_wins = (results["model_qini"] > results["random_qini"]).sum()

    print(f"Datasets where model Qini beats random: {model_qini_wins}/{len(seeds)}")

    print("=" * 100)

    # Plot mean curves across the five datasets.
    plt.figure(figsize=(10, 6))

    for name, label, style in [
        ("model", "T-Learner", "-"),
        ("random", "Random targeting", "--"),
        ("oracle", "Oracle (true ITE)", ":"),
    ]:
        curves = np.asarray(mean_curves[name])
        average_curve = curves.mean(axis=0)

        plt.plot(
            common_fractions,
            average_curve,
            label=label,
            linestyle=style,
        )

    plt.xlabel("Fraction of customers targeted")
    plt.ylabel("Mean cumulative incremental gain per customer")
    plt.title("CAUSAL-BANK: Multi-Seed Uplift Gain Curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "research/uplift_curve_stability.png",
        dpi=300,
    )

    print("\nSaved plot to research/uplift_curve_stability.png")


if __name__ == "__main__":
    main()
