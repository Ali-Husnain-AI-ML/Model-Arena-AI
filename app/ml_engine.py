"""Model Arena AI: reliable tabular classification benchmarking."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def train_classification_models(
    df: pd.DataFrame,
    target_column: str,
    drop_columns: list[str] | None = None,
    test_size: float = 0.20,
    random_state: int = 42,
    cv_folds: int = 5,
) -> dict[str, Any]:
    """Train, cross-validate, and compare classification models.

    Preprocessing is fitted inside each CV fold and again on the full training
    partition, preventing leakage from validation/test data.
    Models are ranked by mean cross-validation weighted F1, not by one tiny
    holdout set. A near-tie is reported explicitly rather than silently
    awarding first place based on dictionary insertion order.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Dataset is empty.")
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist.")
    if not 0 < test_size < 0.5:
        raise ValueError("test_size must be greater than 0 and less than 0.5.")
    if cv_folds < 3:
        raise ValueError("Use at least 3 cross-validation folds.")

    original_rows = len(df)
    data = df.drop_duplicates().copy()
    data = data.dropna(subset=[target_column])
    removed_duplicates = original_rows - len(data)

    columns_to_drop = [
        col for col in (drop_columns or [])
        if col in data.columns and col != target_column
    ]
    data = data.drop(columns=columns_to_drop)

    X = data.drop(columns=[target_column])
    y = data[target_column]
    if X.shape[1] == 0:
        raise ValueError("No feature columns remain after exclusions.")
    if y.nunique() < 2:
        raise ValueError("Classification requires at least two target classes.")

    class_counts = y.value_counts()
    if class_counts.min() < cv_folds + 1:
        raise ValueError(
            f"Each class needs at least {cv_folds + 1} records for "
            f"{cv_folds}-fold CV plus a holdout test. Smallest class has "
            f"{class_counts.min()} records."
        )
    if len(data) < 100:
        raise ValueError(
            "This dataset has fewer than 100 usable rows. Use a larger "
            "dataset for meaningful model comparison; the old 20-row demo "
            "is only suitable for checking the data-inspection screen."
        )

    numeric_columns = X.select_dtypes(include="number" ).columns.tolist()
    categorical_columns = [col for col in X.columns if col not in numeric_columns]

    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    train_class_counts = y_train.value_counts()
    if train_class_counts.min() < cv_folds:
        raise ValueError(
            "Not enough examples of every class in the training split "
            f"for {cv_folds}-fold cross-validation."
        )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=160, max_depth=10, min_samples_leaf=3,
            class_weight="balanced_subsample", random_state=random_state, n_jobs=-1
        ),
        "Support Vector Machine": SVC(class_weight="balanced"),
    }

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    results: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}

    for model_name, model in models.items():
        started = time.perf_counter()
        try:
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model),
            ])
            cv_scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring="f1_weighted",
                n_jobs=1,
                error_score="raise",
            )
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            labels = sorted(pd.unique(y), key=str)
            result = {
                "model_name": model_name,
                "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
                "precision": round(float(precision_score(y_test, predictions, average="weighted", zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, predictions, average="weighted", zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, predictions, average="weighted", zero_division=0)), 4),
                "cv_f1_mean": round(float(cv_scores.mean()), 4),
                "cv_f1_std": round(float(cv_scores.std()), 4),
                "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
                "class_labels": [str(label) for label in labels],
                "training_time": round(time.perf_counter() - started, 4),
                "status": "success",
                "error": None,
            }
            results.append(result)
            trained_models[model_name] = pipeline
        except Exception as exc:
            results.append({
                "model_name": model_name,
                "status": "failed",
                "training_time": round(time.perf_counter() - started, 4),
                "error": str(exc),
            })

    successful = [r for r in results if r["status"] == "success"]
    if not successful:
        raise RuntimeError("All models failed. Check the dataset and training errors.")

    leaderboard = sorted(
        successful,
        key=lambda r: (r["cv_f1_mean"], r["f1_score"], r["accuracy"]),
        reverse=True,
    )

    # Treat close CV results as a near-tie. Do not invent a clear champion.
    top_score = leaderboard[0]["cv_f1_mean"]
    tied = [r["model_name"] for r in leaderboard if top_score - r["cv_f1_mean"] <= 0.005]
    winner = tied[0] if len(tied) == 1 else "Near-tie: " + " / ".join(tied)

    return {
        "leaderboard": leaderboard,
        "all_results": results,
        "winner": winner,
        "winner_candidates": tied,
        "ranking_metric": "mean 5-fold cross-validation weighted F1-score",
        "cv_folds": cv_folds,
        "trained_models": trained_models,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "dropped_duplicates": removed_duplicates,
        "excluded_columns": columns_to_drop,
        "features_used": X.columns.tolist(),
        "target_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
    }
