"""
Synthetic dataset generator for bank customer churn analysis.

This script creates a synthetic dataset representing customers of a retail
bank.  Each record describes demographic details, account attributes,
transactional behaviour and an associated churn flag.  The churn target is
generated using a probabilistic model that considers tenure, number of
products, customer satisfaction, and the number of complaints.  These
relationships are intentionally designed to mimic typical drivers of churn
observed in the banking industry.  You can adjust the number of samples or
random seed from the command line if needed.
"""

import argparse
import os
import numpy as np
import pandas as pd

def generate_synthetic_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic customer dataset.

    Parameters
    ----------
    n_samples : int, optional
        Number of customer records to generate, by default 5000.
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    pd.DataFrame
        DataFrame with synthetic customer information and churn labels.
    """
    rng = np.random.default_rng(seed)

    # Categorical features
    genders = rng.choice(["Male", "Female"], size=n_samples)
    marital_statuses = rng.choice(["Single", "Married", "Divorced", "Widowed"], size=n_samples)

    # Numerical features
    ages = rng.integers(18, 75, size=n_samples)
    tenure = rng.integers(0, 10, size=n_samples)  # years with the bank
    balance = np.round(rng.normal(loc=50000, scale=20000, size=n_samples).clip(0), 2)
    products_number = rng.integers(1, 5, size=n_samples)
    has_credit_card = rng.choice([0, 1], size=n_samples, p=[0.3, 0.7])
    is_active_member = rng.choice([0, 1], size=n_samples, p=[0.4, 0.6])
    estimated_salary = np.round(rng.normal(loc=70000, scale=30000, size=n_samples).clip(20000, 200000), 2)
    transactions_last_month = rng.integers(0, 40, size=n_samples)
    num_complaints = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.75, 0.15, 0.07, 0.03])
    satisfaction_score = rng.integers(1, 11, size=n_samples)  # 1–10 scale

    # Revenue (estimated monthly revenue contribution per customer)
    base_rev = rng.normal(loc=100, scale=40, size=n_samples)
    revenue = np.round((base_rev + products_number * 20 + is_active_member * 30 + (10 - num_complaints) * 5).clip(10), 2)

    # Compute churn probability
    # Logistic function influenced by tenure, products_number, satisfaction, and complaints
    # Lower tenure, fewer products, low satisfaction and more complaints increase churn probability
    logit = (
        -0.4 * tenure
        -0.3 * products_number
        -0.5 * satisfaction_score
        + 1.2 * num_complaints
        + rng.normal(0, 1, size=n_samples)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = (rng.random(size=n_samples) < churn_prob).astype(int)

    # Assemble into DataFrame
    df = pd.DataFrame({
        "CustomerID": [f"CUST{100000+i}" for i in range(n_samples)],
        "Gender": genders,
        "MaritalStatus": marital_statuses,
        "Age": ages,
        "Tenure": tenure,
        "Balance": balance,
        "ProductsNumber": products_number,
        "HasCreditCard": has_credit_card,
        "IsActiveMember": is_active_member,
        "EstimatedSalary": estimated_salary,
        "TransactionsLastMonth": transactions_last_month,
        "NumComplaints": num_complaints,
        "SatisfactionScore": satisfaction_score,
        "Revenue": revenue,
        "Churn": churn,
    })

    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic bank customer churn data.")
    parser.add_argument("--output", default="customer_churn_data.csv", help="Output CSV filename")
    parser.add_argument("--n_samples", type=int, default=5000, help="Number of samples to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    df = generate_synthetic_data(n_samples=args.n_samples, seed=args.seed)
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.output)
    df.to_csv(output_path, index=False)
    print(f"Synthetic data generated with {len(df)} rows and saved to {output_path}")


if __name__ == "__main__":
    main()