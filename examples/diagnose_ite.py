"""Diagnose treatment-effect heterogeneity in synthetic banking data."""

import numpy as np

from causalbank.data.synthetic import generate_synthetic_bank_data


def main():
    """Summarize the true individual treatment effects."""

    data = generate_synthetic_bank_data(
        n_customers=10_000,
        random_state=42,
    )

    true_ite = data["true_ite"]

    print("\nTRUE TREATMENT EFFECT DIAGNOSTICS")
    print("=" * 48)
    print(f"Customers:              {len(data)}")
    print(f"Mean true ITE:          {true_ite.mean():.6f}")
    print(f"Standard deviation:     {true_ite.std():.6f}")
    print(f"Minimum true ITE:       {true_ite.min():.6f}")
    print(f"25th percentile:        {np.percentile(true_ite, 25):.6f}")
    print(f"Median true ITE:         {np.median(true_ite):.6f}")
    print(f"75th percentile:        {np.percentile(true_ite, 75):.6f}")
    print(f"Maximum true ITE:       {true_ite.max():.6f}")
    print("=" * 48)


if __name__ == "__main__":
    main()
