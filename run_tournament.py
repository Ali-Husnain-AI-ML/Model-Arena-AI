
import pandas as pd

from app.ml_engine import train_classification_models
from app.memory import save_experiment, get_recent_experiments


def main():

    print("\nMODEL ARENA AI - EXPERIMENT SYSTEM")

    # Load dataset
    dataset_path = "data/sample/customer_churn.csv"
    df = pd.read_csv(dataset_path)

    print("\nDataset loaded successfully.")

    # Run model tournament
    results = train_classification_models(
        df=df,
        target_column="churn",
        drop_columns=["customer_id"]
    )

    print("\nTournament completed!")
    print("Recommended model:", results["winner"])

    # Save experiment in SQLite
    experiment_id = save_experiment(
        dataset_name="customer_churn.csv",
        target_column="churn",
        results=results
    )

    print("\nExperiment saved successfully!")
    print("Experiment ID:", experiment_id)

    # Retrieve previous experiments
    history = get_recent_experiments(limit=5)

    print("\n========== EXPERIMENT HISTORY ==========")

    for experiment in history:
        print("\nExperiment ID:", experiment["id"])
        print("Dataset:", experiment["dataset_name"])
        print("Best Model:", experiment["best_model"])
        print("Date:", experiment["created_at"])

    print("\nSQLITE MEMORY TEST SUCCESSFUL!")


if __name__ == "__main__":
    main()
