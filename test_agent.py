import json
from app.agent import run_agent


def main():
    print("\nMODEL ARENA AI - INTELLIGENT AGENT TEST")
    print("=" * 50)

    result = run_agent(
        user_request=(
            "Inspect my customer churn dataset, "
            "train different ML models and compare their performance."
        ),
        dataset_path="data/sample/customer_churn.csv",
        target_column="churn",
        drop_columns=["customer_id"]
    )

    print("\nAI SELECTED ROUTE:")
    print(result.get("route"))

    print("\nAI REASON:")
    print(result.get("reason"))

    print("\nAGENT RESULT:")
    print(json.dumps(result.get("result"), indent=4, default=str))

    if result.get("error"):
        print("\nERROR:", result["error"])

    print("\nAGENT TEST COMPLETED!")


if __name__ == "__main__":
    main()
