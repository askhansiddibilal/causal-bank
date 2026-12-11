from pathlib import Path

import pandas as pd
from scipy import stats

INPUT_FILE = Path("research/scenario_multiseed_results.csv")
OUTPUT_FILE = Path("research/scenario_uncertainty_results.csv")


def analyze_scenario(group: pd.DataFrame) -> dict:
    """Calculate paired uncertainty intervals for one scenario."""

    differences = group["model_mae"] - group["baseline_mae"]
    n = len(differences)

    if n < 2:
        raise ValueError("At least two paired observations are required.")

    mean_difference = differences.mean()
    standard_deviation = differences.std(ddof=1)
    standard_error = stats.sem(differences)

    critical_value = stats.t.ppf(0.975, df=n - 1)
    margin_of_error = critical_value * standard_error

    t_statistic = mean_difference / standard_error
    p_value = 2 * stats.t.sf(abs(t_statistic), df=n - 1)

    return {
        "scenario": group["scenario"].iloc[0],
        "n_seeds": n,
        "mean_mae_difference": mean_difference,
        "std_mae_difference": standard_deviation,
        "standard_error": standard_error,
        "ci_95_lower": mean_difference - margin_of_error,
        "ci_95_upper": mean_difference + margin_of_error,
        "p_value": p_value,
        "model_wins": int((differences < 0).sum()),
        "baseline_wins": int((differences > 0).sum()),
        "ties": int((differences == 0).sum()),
    }


def main() -> None:
    data = pd.read_csv(INPUT_FILE)

    required_columns = {
        "scenario",
        "seed",
        "model_mae",
        "baseline_mae",
    }

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(f"Missing CSV columns: {sorted(missing_columns)}")

    if data.duplicated(["scenario", "seed"]).any():
        raise ValueError("Duplicate scenario and seed combinations found.")

    results = []

    for scenario, group in data.groupby("scenario", sort=True):
        group = group.sort_values("seed")

        results.append(analyze_scenario(group))

    results_df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_FILE, index=False)

    print("\nPAIRED MAE UNCERTAINTY ANALYSIS")
    print("=" * 90)

    for _, row in results_df.iterrows():
        print(f"\nScenario: {row['scenario']}")
        print(f"Dataset seeds: {row['n_seeds']}")
        print(f"Mean paired MAE difference: {row['mean_mae_difference']:.6f}")
        print(
            "95% confidence interval: "
            f"[{row['ci_95_lower']:.6f}, "
            f"{row['ci_95_upper']:.6f}]"
        )
        print(f"P-value: {row['p_value']:.6f}")
        print(
            f"Model wins: {row['model_wins']} | Baseline wins: {row['baseline_wins']}"
        )

        if row["ci_95_lower"] > 0:
            print("Interpretation: Evidence favours the constant-effect baseline.")
        elif row["ci_95_upper"] < 0:
            print("Interpretation: Evidence favours the T-Learner.")
        else:
            print("Interpretation: No clear difference established by this interval.")

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
