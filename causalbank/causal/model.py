"""Define the causal model for randomized banking interventions."""

import pandas as pd
from dowhy import CausalModel


def build_causal_model(
    data: pd.DataFrame,
    treatment_column: str = "treatment",
    outcome_column: str = "repaid_30d",
) -> CausalModel:
    """Build a DoWhy causal model for randomized banking interventions."""

    confounders = [
        "monthly_income",
        "outstanding_balance",
        "days_past_due",
        "prior_missed_payments",
        "credit_utilization",
    ]

    required_columns = {
        treatment_column,
        outcome_column,
        *confounders,
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if data.empty:
        raise ValueError("Input data must not be empty.")

    graph = """
    digraph {
        monthly_income -> repaid_30d;
        outstanding_balance -> repaid_30d;
        days_past_due -> repaid_30d;
        prior_missed_payments -> repaid_30d;
        credit_utilization -> repaid_30d;

        treatment -> repaid_30d;
    }
    """

    model = CausalModel(
        data=data,
        treatment=treatment_column,
        outcome=outcome_column,
        graph=graph,
        effect_modifiers=[],
    )

    return model


def estimate_causal_effect(model: CausalModel):
    """Identify and estimate the average treatment effect using DoWhy."""

    estimand = model.identify_effect()

    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.linear_regression",
        effect_modifiers=[],
    )

    return estimate
