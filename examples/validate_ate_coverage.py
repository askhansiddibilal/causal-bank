"""Evaluate confidence interval coverage across simulations."""

from causalbank.causal.inference import estimate_ate_inference
from causalbank.data.synthetic import generate_synthetic_bank_data


def main():
    n_simulations = 100
    n_customers = 5000

    covered = 0
    errors = []

    for seed in range(n_simulations):
        data = generate_synthetic_bank_data(
            n_customers=n_customers,
            random_state=seed,
        )

        true_ate = float(data["true_ite"].mean())
        result = estimate_ate_inference(data)

        lower = result["confidence_interval_lower"]
        upper = result["confidence_interval_upper"]

        if lower <= true_ate <= upper:
            covered += 1

        errors.append(abs(result["ate"] - true_ate))

    coverage = covered / n_simulations
    mean_absolute_error = sum(errors) / n_simulations

    print("\nCAUSAL-BANK: CONFIDENCE INTERVAL COVERAGE")
    print("-" * 45)
    print(f"Simulations:          {n_simulations}")
    print(f"Customers per run:    {n_customers}")
    print(f"Intervals containing truth: {covered}")
    print(f"Empirical coverage:   {coverage:.1%}")
    print(f"Mean absolute error:  {mean_absolute_error:.4f}")
    print("-" * 45)


if __name__ == "__main__":
    main()
