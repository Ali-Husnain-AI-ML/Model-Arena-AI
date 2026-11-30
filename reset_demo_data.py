import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ["MODEL_ARENA_ROOT"])

print("\nMODEL ARENA AI - DATA RESET")
print("=" * 45)

# 1. Remove old SQLite database and sidecar files
for name in [
    "model_arena.db",
    "model_arena.db-wal",
    "model_arena.db-shm",
    "model_arena.db-journal",
]:
    path = root / "database" / name
    if path.exists():
        path.unlink()
        print("Removed database:", name)

# 2. Clear generated reports, trained model files,
# uploaded demo files, and evaluation logs.
for relative in [
    "outputs/reports",
    "outputs/models",
    "data/uploads",
    "logs",
]:
    folder = root / relative
    folder.mkdir(parents=True, exist_ok=True)

    for item in folder.iterdir():
        if item.name == ".gitkeep":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()

    print("Cleaned:", relative)

# 3. Remove the old 20-row sample CSV
sample_dir = root / "data" / "sample"
sample_dir.mkdir(parents=True, exist_ok=True)

csv_path = sample_dir / "customer_churn.csv"

if csv_path.exists():
    csv_path.unlink()

# 4. Generate a new reproducible synthetic dataset
rng = np.random.default_rng(2026)
n = 1200

age = rng.integers(18, 76, n)
tenure = rng.integers(1, 73, n)

contract = rng.choice(
    ["Monthly", "Yearly", "Two-year"],
    size=n,
    p=[0.55, 0.30, 0.15],
)

region = rng.choice(
    ["Lahore", "Karachi", "Islamabad",
     "Rawalpindi", "Peshawar", "Quetta"],
    size=n,
)

internet = rng.choice(
    ["Fiber", "DSL", "None"],
    size=n,
    p=[0.45, 0.35, 0.20],
)

tech_support = rng.choice(
    ["Yes", "No"],
    size=n,
    p=[0.40, 0.60],
).astype(object)

payment = rng.choice(
    ["Electronic check", "Bank transfer",
     "Credit card", "Cash"],
    size=n,
)

monthly_bill = np.clip(
    rng.normal(75, 22, n), 20, 160
).round(2)

tickets = rng.poisson(1.5, n)
autopay = rng.choice(["Yes", "No"], size=n)

# Create a synthetic churn pattern.
contract_effect = np.select(
    [
        contract == "Monthly",
        contract == "Yearly",
        contract == "Two-year",
    ],
    [0.75, -0.15, -0.85],
)

support_effect = np.where(
    tech_support == "No", 0.55,
    np.where(tech_support == "Yes", 0.0, 0.15)
)

payment_effect = np.where(
    payment == "Electronic check", 0.35, 0.0
)

internet_effect = np.where(
    internet == "Fiber", 0.20, 0.0
)

logit = (
    -1.10
    + contract_effect
    - 0.022 * (tenure - 24)
    + 0.009 * (monthly_bill - 75)
    + support_effect
    + payment_effect
    + internet_effect
    + 0.13 * tickets
)

probability = 1 / (1 + np.exp(-logit))
churn = (rng.random(n) < probability).astype(int)

# Add a small amount of missing data for inspection
missing_bill_indices = rng.choice(n, 24, replace=False)
monthly_bill[missing_bill_indices] = np.nan

missing_support_indices = rng.choice(n, 12, replace=False)
tech_support[missing_support_indices] = np.nan

df = pd.DataFrame({
    "customer_id": np.arange(20001, 20001 + n),
    "age": age,
    "monthly_bill": monthly_bill,
    "tenure_months": tenure,
    "contract_type": contract,
    "region": region,
    "internet_service": internet,
    "tech_support": tech_support,
    "payment_method": payment,
    "support_tickets_90d": tickets,
    "autopay": autopay,
    "churn": churn,
})

df.to_csv(csv_path, index=False)

print("\nNEW SAMPLE DATASET CREATED!")
print("File:", csv_path)
print("Total rows:", len(df))
print("Total columns:", len(df.columns))
print("Churn distribution:")
print(df["churn"].value_counts().to_dict())
print("Missing values:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

print("\nDATA RESET AND DATASET GENERATION SUCCESSFUL!")
