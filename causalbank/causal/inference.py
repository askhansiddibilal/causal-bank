"""Statistical inference for randomized banking experiments."""

import numpy as np
import pandas as pd
from scipy.stats import norm


def estimate_ate_inference(
    data: pd.DataFrame,
    treatment_column: str = "treatment",
    outcome_column: str = "repaid_30d",
    confidence_level: float = 0.95,
) -> dict[str, float | int]:
    """Estimate ATE, standard error, confidence interval, and p-value."""
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    required_columns = {treatment_column, outcome_column}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if data.empty:
        raise ValueError("Input data must not be empty.")

    if data[treatment_column].isna().any():
        raise ValueError("Treatment column contains missing values.")

    if data[outcome_column].isna().any():
        raise ValueError("Outcome column contains missing values.")

    if not set(data[treatment_column].unique()).issubset({0, 1}):
        raise ValueError("Treatment column must contain only 0 and 1.")

    if not set(data[outcome_column].unique()).issubset({0, 1}):
        raise ValueError("Outcome column must contain only 0 and 1.")

    treated = data.loc[data[treatment_column] == 1, outcome_column]
    control = data.loc[data[treatment_column] == 0, outcome_column]

    if treated.empty or control.empty:
        raise ValueError("Both treatment and control groups must contain customers.")

    treatment_rate = float(treated.mean())
    control_rate = float(control.mean())
    ate = treatment_rate - control_rate

    standard_error = float(
        np.sqrt(
            treatment_rate * (1 - treatment_rate) / len(treated)
            + control_rate * (1 - control_rate) / len(control)
        )
    )

    alpha = 1 - confidence_level
    critical_value = float(norm.ppf(1 - alpha / 2))
    margin_of_error = critical_value * standard_error

    confidence_interval_lower = ate - margin_of_error
    confidence_interval_upper = ate + margin_of_error

    if standard_error == 0:
        p_value = 1.0 if ate == 0 else 0.0
        z_statistic = 0.0 if ate == 0 else float("inf")
    else:
        z_statistic = ate / standard_error
        p_value = float(2 * norm.sf(abs(z_statistic)))

    return {
        "treatment_rate": treatment_rate,
        "control_rate": control_rate,
        "ate": ate,
        "standard_error": standard_error,
        "confidence_level": confidence_level,
        "confidence_interval_lower": confidence_interval_lower,
        "confidence_interval_upper": confidence_interval_upper,
        "z_statistic": z_statistic,
        "p_value": p_value,
        "treatment_count": len(treated),
        "control_count": len(control),
    }
