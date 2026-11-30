
from app.tools import (
    inspect_dataset_tool,
    run_tournament_tool,
    get_experiment_history_tool,
    export_report_tool,
)


def main():

    dataset_path = "data/sample/customer_churn.csv"

    print("\nMODEL ARENA AI - TOOLS INTEGRATION TEST")

    print("\n1. Testing Dataset Inspector...")

    inspection = inspect_dataset_tool(
        file_path=dataset_path,
        target_column="churn"
    )

    print("Rows:", inspection["report"]["rows"])
    print("Columns:", inspection["report"]["columns"])

    print("\n2. Testing Model Tournament...")

    tournament = run_tournament_tool(
        file_path=dataset_path,
        target_column="churn",
        drop_columns=["customer_id"]
    )

    print("Experiment ID:", tournament["experiment_id"])
    print("Best Model:", tournament["winner"])

    print("\n3. Testing SQLite History...")

    history = get_experiment_history_tool(limit=5)
    print("Saved Experiments:", len(history))

    print("\n4. Testing File Saver...")

    report = export_report_tool(
        experiment_id=tournament["experiment_id"]
    )

    print("Report Status:", report["status"])
    print("Markdown:", report["markdown_report"])
    print("JSON:", report["json_report"])

    print("\nALL TOOLS TESTED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
