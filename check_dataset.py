
import pandas as pd

from app.dataset_inspector import inspect_dataframe


# Load our sample CSV dataset
file_path = "data/sample/customer_churn.csv"

print("Loading dataset...")

df = pd.read_csv(file_path)

# Inspect the dataset
report = inspect_dataframe(
    df,
    target_column="churn"
)

print("\n========== MODEL ARENA DATASET REPORT ==========")

print("\nTotal Rows:", report["rows"])
print("Total Columns:", report["columns"])

print("\nNumeric Columns:")
print(report["numeric_columns"])

print("\nCategorical Columns:")
print(report["categorical_columns"])

print("\nMissing Values:")
print(report["missing_values"])

print("\nDuplicate Rows:")
print(report["duplicate_rows"])

print("\nTarget Distribution:")
print(report["target_distribution"])

print("\nWarnings:")
for warning in report["warnings"]:
    print("-", warning)

print("\nDATASET INSPECTION SUCCESSFUL!")
