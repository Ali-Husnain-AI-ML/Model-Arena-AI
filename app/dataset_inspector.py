
import pandas as pd


class DatasetInspectionError(ValueError):
    """Raised when a dataset cannot be inspected."""


def inspect_dataframe(
    df: pd.DataFrame,
    target_column: str | None = None
) -> dict:
    """
    Inspect a tabular dataset and return
    a structured summary.
    """

    if not isinstance(df, pd.DataFrame):
        raise DatasetInspectionError(
            "Input must be a Pandas DataFrame."
        )

    if df.empty:
        raise DatasetInspectionError(
            "Dataset is empty. Please provide valid data."
        )

    if len(df.columns) == 0:
        raise DatasetInspectionError(
            "Dataset contains no columns."
        )

    if df.columns.duplicated().any():
        raise DatasetInspectionError(
            "Dataset contains duplicate column names."
        )

    if target_column is not None:
        if target_column not in df.columns:
            raise DatasetInspectionError(
                f"Target column '{target_column}' was not found."
            )

    # Basic dataset information
    rows, columns = df.shape

    # Column types
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Missing value analysis
    missing_values = {}

    for column in df.columns:
        count = int(df[column].isna().sum())

        if count > 0:
            missing_values[column] = {
                "count": count,
                "percentage": round(
                    count / rows * 100, 2
                )
            }

    # Duplicate rows
    duplicate_rows = int(df.duplicated().sum())

    # Constant columns
    constant_columns = [
        column
        for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]

    # Target distribution
    target_distribution = {}

    if target_column is not None:
        distribution = df[target_column].value_counts(
            dropna=False
        )

        target_distribution = {
            str(label) if pd.notna(label) else "Missing":
                int(count)
            for label, count in distribution.items()
        }

    # Warnings
    warnings = []

    if missing_values:
        warnings.append(
            "Dataset contains missing values."
        )

    if duplicate_rows > 0:
        warnings.append(
            f"Found {duplicate_rows} duplicate rows."
        )

    if constant_columns:
        warnings.append(
            "Some columns contain only one unique value."
        )

    if rows < 20:
        warnings.append(
            "Dataset is very small. Model evaluation "
            "may be unreliable."
        )

    return {
        "rows": rows,
        "columns": columns,
        "column_names": df.columns.tolist(),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "constant_columns": constant_columns,
        "target_column": target_column,
        "target_distribution": target_distribution,
        "warnings": warnings
    }
