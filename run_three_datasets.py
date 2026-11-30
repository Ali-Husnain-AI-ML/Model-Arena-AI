from pathlib import Path
import pandas as pd
from app.ml_engine import train_classification_models

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "data" / "sample"

DATASETS = [
    ("customer_churn.csv", "churn", ["customer_id"]),
    ("loan_default.csv", "default", ["applicant_id"]),
    ("employee_attrition.csv", "attrition", ["employee_id"]),
]


def main():
    print("\nMODEL ARENA AI - THREE DATASET BENCHMARK")
    print("Ranking uses mean 5-fold cross-validation weighted F1.")
    print("Holdout scores are shown separately for transparency.\n")

    for filename, target, excluded in DATASETS:
        path = SAMPLES / filename
        print("=" * 72)
        print(f"DATASET: {filename} | TARGET: {target}")
        print("=" * 72)
        df = pd.read_csv(path)
        result = train_classification_models(
            df=df,
            target_column=target,
            drop_columns=excluded,
        )
        print(f"Rows: {len(df)} | Features used: {len(result['features_used'])}")
        print(f"Training rows: {result['train_size']} | Holdout rows: {result['test_size']}")
        print(f"Ranking metric: {result['ranking_metric']}")
        print("\nRanked models:")
        for rank, model in enumerate(result["leaderboard"], start=1):
            print(
                f"{rank}. {model['model_name']:<24} "
                f"CV F1: {model['cv_f1_mean']:.3f} "
                f"(+/- {model['cv_f1_std']:.3f}) | "
                f"Holdout F1: {model['f1_score']:.3f} | "
                f"Accuracy: {model['accuracy']:.3f}"
            )
        print(f"\nRecommendation: {result['winner']}\n")

    print("All three dataset benchmarks completed.")
    print("Reminder: these are synthetic demonstration datasets, not real-world evidence.")


if __name__ == "__main__":
    main()
