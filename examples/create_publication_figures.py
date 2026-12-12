from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "research" / "scenario_multiseed_dr_selection_summary.csv"

OUTPUT_DIR = PROJECT_ROOT / "research" / "figures"

SCENARIO_ORDER = [
    "baseline",
    "weak_effect",
    "constant_effect",
    "moderate_heterogeneity",
    "strong_heterogeneity",
    "high_heterogeneity_matched",
    "heterogeneous_assignment",
]

SCENARIO_LABELS = {
    "baseline": "Baseline",
    "weak_effect": "Weak effect",
    "constant_effect": "Constant effect",
    "moderate_heterogeneity": "Moderate heterogeneity",
    "strong_heterogeneity": "Strong heterogeneity",
    "high_heterogeneity_matched": "High heterogeneity (matched)",
    "heterogeneous_assignment": "Heterogeneous assignment",
}

COMPARISONS = [
    {
        "name": "random",
        "title": "Model versus random targeting",
        "mean": "paired_gain_vs_random_mean",
        "lower": "paired_gain_vs_random_cross_seed_ci_lower",
        "upper": "paired_gain_vs_random_cross_seed_ci_upper",
        "filename": "figure_1_model_vs_random",
        "note": (
            "Positive values favor model-based targeting; "
            "negative values favor random targeting."
        ),
    },
    {
        "name": "none",
        "title": "Model versus no intervention",
        "mean": "paired_gain_vs_none_mean",
        "lower": "paired_gain_vs_none_cross_seed_ci_lower",
        "upper": "paired_gain_vs_none_cross_seed_ci_upper",
        "filename": "figure_2_model_vs_no_intervention",
        "note": (
            "Positive values favor model-based targeting; "
            "negative values favor no intervention."
        ),
    },
    {
        "name": "all",
        "title": "Model versus treating everyone",
        "mean": "paired_gain_vs_all_mean",
        "lower": "paired_gain_vs_all_cross_seed_ci_lower",
        "upper": "paired_gain_vs_all_cross_seed_ci_upper",
        "filename": "figure_3_model_vs_treat_all",
        "note": (
            "Positive values favor model-based targeting; "
            "negative values favor treating everyone. "
            "Capacity differs: model targets 30%, treat-all targets 100%."
        ),
    },
]


def load_results() -> pd.DataFrame:
    """Load and validate the multi-seed research summary."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Research summary not found: {INPUT_FILE}")

    data = pd.read_csv(INPUT_FILE)

    required_columns = {"scenario"}

    for comparison in COMPARISONS:
        required_columns.update(
            {
                comparison["mean"],
                comparison["lower"],
                comparison["upper"],
            }
        )

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if data["scenario"].duplicated().any():
        raise ValueError("The summary contains duplicate scenario names.")

    if set(data["scenario"]) != set(SCENARIO_ORDER):
        raise ValueError(
            "The scenarios in the CSV do not match the expected "
            "seven research scenarios."
        )

    data = data.set_index("scenario").loc[SCENARIO_ORDER].reset_index()

    for comparison in COMPARISONS:
        columns = [
            comparison["mean"],
            comparison["lower"],
            comparison["upper"],
        ]

        if data[columns].isna().any().any():
            raise ValueError(f"Missing values found in {comparison['name']} results.")

        if not np.isfinite(data[columns].to_numpy()).all():
            raise ValueError(
                f"Non-finite values found in {comparison['name']} results."
            )

        if (data[comparison["lower"]] > data[comparison["upper"]]).any():
            raise ValueError(f"Invalid confidence interval in {comparison['name']}.")

    return data


def create_forest_plot(
    data: pd.DataFrame,
    comparison: dict,
) -> None:
    """Create a forest plot of paired cross-seed policy gains."""

    labels = [SCENARIO_LABELS[scenario] for scenario in data["scenario"]]

    means = data[comparison["mean"]].to_numpy()
    lower = data[comparison["lower"]].to_numpy()
    upper = data[comparison["upper"]].to_numpy()

    lower_errors = means - lower
    upper_errors = upper - means

    positions = np.arange(len(data))

    fig, ax = plt.subplots(figsize=(10, 6.5))

    ax.errorbar(
        means,
        positions,
        xerr=np.vstack([lower_errors, upper_errors]),
        fmt="o",
        markersize=7,
        capsize=4,
        elinewidth=1.6,
        color="#2367A5",
        ecolor="#5689B8",
        markerfacecolor="#2367A5",
        markeredgecolor="white",
        markeredgewidth=0.8,
    )

    ax.axvline(
        0,
        color="#333333",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        "Paired policy-value difference (95% cross-seed CI)",
        fontsize=10,
    )

    ax.set_title(
        comparison["title"],
        fontsize=14,
        fontweight="bold",
        pad=16,
    )

    ax.text(
        0.5,
        -0.17,
        comparison["note"],
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color="#444444",
        wrap=True,
    )

    ax.grid(
        axis="x",
        linestyle=":",
        linewidth=0.8,
        alpha=0.5,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    filename = comparison["filename"]

    fig.savefig(
        OUTPUT_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_DIR / f"{filename}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Created {filename}.png")
    print(f"Created {filename}.pdf")


def main() -> None:
    """Generate all publication-quality research figures."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_results()

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 14,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    print("CAUSAL-BANK publication figure generation")
    print(f"Input: {INPUT_FILE}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Scenarios validated: {len(data)}")
    print()

    for comparison in COMPARISONS:
        create_forest_plot(data, comparison)

    print()
    print("All six figure files were generated successfully.")


if __name__ == "__main__":
    main()
