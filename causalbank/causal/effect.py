"""Estimate average treatment effects from randomized banking experiments."""

import pandas as pd


def estimate_ate(
    data: pd.DataFrame,
    treatment_column: str = "treatment",
    outcome_column: str = "repaid_30d",
) -> dict[str, float | int]:
    """Estimate the average treatment effect using a difference in means.

    This estimator is appropriate for a randomized experiment with
    binary treatment and binary outcome.

    Returns treatment and control repayment rates, the estimated ATE,
    and the number of customers in each group.
    """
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

    treatment_values = set(data[treatment_column].unique())
    outcome_values = set(data[outcome_column].unique())

    if not treatment_values.issubset({0, 1}):
        raise ValueError("Treatment column must contain only 0 and 1.")

    if not outcome_values.issubset({0, 1}):
        raise ValueError("Outcome column must contain only 0 and 1.")

    treated = data.loc[data[treatment_column] == 1, outcome_column]
    control = data.loc[data[treatment_column] == 0, outcome_column]

    if treated.empty or control.empty:
        raise ValueError("Both treatment and control groups must contain customers.")

    treatment_rate = float(treated.mean())
    control_rate = float(control.mean())

    ate = treatment_rate - control_rate

    return {
        "treatment_rate": treatment_rate,
        "control_rate": control_rate,
        "ate": ate,
        "treatment_count": len(treated),
        "control_count": len(control),
    }
