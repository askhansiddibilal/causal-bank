"""Validate estimated ATE against synthetic ground truth."""

from causalbank.causal.effect import estimate_ate
from causalbank.causal.inference import estimate_ate_inference
from causalbank.data.synthetic import generate_synthetic_bank_data


def main():
    data = generate_synthetic_bank_data(
        n_customers=50_000,
        random_state=42,
    )

    estimated = estimate_ate(data)
    inference = estimate_ate_inference(data)

    true_ate = float(data["true_ite"].mean())
    estimated_ate = estimated["ate"]
    absolute_error = abs(estimated_ate - true_ate)

    print("\nCAUSAL-BANK: SYNTHETIC ATE VALIDATION")
    print("-" * 45)

    print(f"True ATE:              {true_ate:.4f}")
    print(f"Estimated ATE:         {estimated_ate:.4f}")
    print(f"Absolute error:        {absolute_error:.4f}")

    print(
        "95% confidence interval: "
        f"[{inference['confidence_interval_lower']:.4f}, "
        f"{inference['confidence_interval_upper']:.4f}]"
    )

    print(f"P-value:               {inference['p_value']:.6f}")

    contains_truth = (
        inference["confidence_interval_lower"]
        <= true_ate
        <= inference["confidence_interval_upper"]
    )

    print(f"Confidence interval contains true ATE: {contains_truth}")

    print("-" * 45)


if __name__ == "__main__":
    main()
