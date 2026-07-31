"""
Generates a small synthetic customer churn dataset (no real/sensitive data),
as specified in the SRS (section 2.2: synthetic CSV allowed).

Columns: customer_id, age, tenure_months, monthly_charges, contract_type, churn
"""
import numpy as np
import pandas as pd

np.random.seed(42)

N = 1000
contract_types = ["Month-to-month", "One year", "Two year"]
contract_weights = [0.55, 0.25, 0.20]

customer_id = [f"CUST-{1000 + i}" for i in range(N)]
age = np.random.randint(18, 75, size=N)
tenure_months = np.random.randint(0, 73, size=N)
monthly_charges = np.round(np.random.uniform(20, 120, size=N), 2)
contract_type = np.random.choice(contract_types, size=N, p=contract_weights)

# Build churn probability from a few realistic signals:
# - short tenure -> more likely to churn
# - month-to-month contract -> more likely to churn
# - higher monthly charges -> slightly more likely to churn
churn_prob = (
    0.35
    - 0.004 * tenure_months
    + np.where(contract_type == "Month-to-month", 0.20, 0)
    + np.where(contract_type == "One year", 0.00, 0)
    + np.where(contract_type == "Two year", -0.15, 0)
    + 0.0015 * (monthly_charges - 70)
)
churn_prob = np.clip(churn_prob, 0.03, 0.9)
churn = np.random.binomial(1, churn_prob)
churn_label = np.where(churn == 1, "Yes", "No")

df = pd.DataFrame(
    {
        "customer_id": customer_id,
        "age": age,
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "contract_type": contract_type,
        "churn": churn_label,
    }
)

# Sprinkle in a few missing values so the cleaning step in train_model.py has
# something real to do (matches SRS 3.1.2: "handle basic data cleaning").
missing_idx = np.random.choice(N, size=20, replace=False)
df.loc[missing_idx, "monthly_charges"] = np.nan
missing_idx2 = np.random.choice(N, size=10, replace=False)
df.loc[missing_idx2, "age"] = np.nan

df.to_csv("data/dataset.csv", index=False)
print(f"Wrote data/dataset.csv with {len(df)} rows")
print(df["churn"].value_counts(normalize=True))
