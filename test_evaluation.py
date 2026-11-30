
from app.evaluation import (
    log_agent_event,
    get_recent_events,
    get_evaluation_summary
)


def main():

    print("\nMODEL ARENA AI - AGENT EVALUATION TEST")

    # Record a successful execution
    log_agent_event(
        selected_tool="dataset_inspector",
        status="success",
        duration_ms=125.5,
        request_summary="Inspect customer churn dataset"
    )

    # Record a failed execution example
    log_agent_event(
        selected_tool="model_trainer",
        status="failure",
        duration_ms=85.2,
        error="Sample test failure",
        request_summary="Test failure logging"
    )

    # Retrieve recent events
    events = get_recent_events(limit=5)

    print("\nRecent Agent Events:")

    for event in events:
        print("\nTool:", event["selected_tool"])
        print("Status:", event["status"])
        print("Duration:", event["duration_ms"], "ms")
        print("Error:", event["error"])

    # Display evaluation statistics
    summary = get_evaluation_summary()

    print("\nEvaluation Summary:")
    print(summary)

    print("\nAGENT EVALUATION TEST SUCCESSFUL!")


if __name__ == "__main__":
    main()
