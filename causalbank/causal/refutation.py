"""Refutation tools for evaluating causal effect robustness."""

from dowhy import CausalModel


def refute_causal_effect(
    model: CausalModel,
    estimate,
    method_name: str = "placebo_treatment_refuter",
    **kwargs,
):
    """Refute a causal estimate using a DoWhy refutation method."""

    estimand = model.identify_effect()

    # Compatibility workaround for DoWhy versions where AutoIdentifier
    # leaves identifier_method unset.
    if estimand.identifier_method is None:
        estimand.identifier_method = "backdoor"

    result = model.refute_estimate(
        estimand,
        estimate,
        method_name=method_name,
        **kwargs,
    )

    return result
