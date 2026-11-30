
import json
import time
from pathlib import Path

import pandas as pd

from app.dataset_inspector import inspect_dataframe
from app.ml_engine import train_classification_models
from app.memory import save_experiment, get_recent_experiments
from app.evaluation import log_agent_event


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"


def _load_dataset(file_path: str) -> pd.DataFrame:
    """Load and validate a CSV dataset."""

    path = Path(file_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")

    return pd.read_csv(path)


def _record_execution(
    tool_name: str,
    started: float,
    status: str,
    request_summary: str,
    error: str = ""
):
    """Record tool execution in evaluation logs."""

    duration_ms = (time.perf_counter() - started) * 1000

    try:
        log_agent_event(
            selected_tool=tool_name,
            status=status,
            duration_ms=duration_ms,
            error=error,
            request_summary=request_summary
        )
    except Exception as logging_error:
        print("Evaluation logging failed:", logging_error)


def inspect_dataset_tool(
    file_path: str,
    target_column: str | None = None
) -> dict:
    """Inspect dataset quality and structure."""

    started = time.perf_counter()

    try:
        df = _load_dataset(file_path)

        report = inspect_dataframe(
            df,
            target_column=target_column
        )

        result = {
            "dataset_name": Path(file_path).name,
            "report": report
        }

        _record_execution(
            "dataset_inspector",
            started,
            "success",
            f"Inspect dataset: {file_path}"
        )

        return result

    except Exception as error:
        _record_execution(
            "dataset_inspector",
            started,
            "failure",
            f"Inspect dataset: {file_path}",
            str(error)
        )
        raise


def run_tournament_tool(
    file_path: str,
    target_column: str,
    drop_columns: list[str] | None = None
) -> dict:
    """Train, evaluate, compare and save ML models."""

    started = time.perf_counter()

    try:
        df = _load_dataset(file_path)

        results = train_classification_models(
            df=df,
            target_column=target_column,
            drop_columns=drop_columns or []
        )

        experiment_id = save_experiment(
            dataset_name=Path(file_path).name,
            target_column=target_column,
            results=results
        )

        report_files = save_experiment_report(
            experiment_id
        )

        # Return only the useful, serializable results.
        result = {
            "experiment_id": experiment_id,
            "dataset_name": Path(file_path).name,
            "winner": results["winner"],
            "leaderboard": results["leaderboard"],
            "train_size": results["train_size"],
            "test_size": results["test_size"],
            "excluded_columns": results["excluded_columns"],
            "report_files": report_files
        }

        _record_execution(
            "model_tournament",
            started,
            "success",
            f"Run model tournament on {file_path}"
        )

        return result

    except Exception as error:
        _record_execution(
            "model_tournament",
            started,
            "failure",
            f"Run model tournament on {file_path}",
            str(error)
        )
        raise


def get_experiment_history_tool(
    limit: int = 10
) -> list:
    """Retrieve saved experiment history."""

    started = time.perf_counter()

    try:
        history = get_recent_experiments(limit=limit)

        _record_execution(
            "experiment_history",
            started,
            "success",
            "Retrieve experiment history"
        )

        return history

    except Exception as error:
        _record_execution(
            "experiment_history",
            started,
            "failure",
            "Retrieve experiment history",
            str(error)
        )
        raise


def save_experiment_report(
    experiment_id: int
) -> dict:
    """Export an existing experiment as Markdown and JSON."""

    if not isinstance(experiment_id, int) or experiment_id < 1:
        raise ValueError("Invalid experiment ID.")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    experiments = get_recent_experiments(limit=10000)

    experiment = next(
        (
            item for item in experiments
            if item["id"] == experiment_id
        ),
        None
    )

    if experiment is None:
        raise ValueError(
            f"Experiment {experiment_id} was not found."
        )

    lines = [
        "# Model Arena AI - Experiment Report",
        "",
        f"Experiment ID: {experiment['id']}",
        f"Dataset: {experiment['dataset_name']}",
        f"Target: {experiment['target_column']}",
        f"Best Model: {experiment['best_model']}",
        f"Training Records: {experiment['train_size']}",
        f"Testing Records: {experiment['test_size']}",
        f"Created At: {experiment['created_at']}",
        "",
        "## Model Leaderboard",
        "",
        "| Model | Accuracy | Precision | Recall | F1-score |",
        "|---|---:|---:|---:|---:|"
    ]

    for model in experiment["leaderboard"]:
        lines.append(
            f"| {model['model_name']} "
            f"| {model['accuracy']:.4f} "
            f"| {model['precision']:.4f} "
            f"| {model['recall']:.4f} "
            f"| {model['f1_score']:.4f} |"
        )

    markdown_path = REPORT_DIR / f"experiment_{experiment_id}.md"
    json_path = REPORT_DIR / f"experiment_{experiment_id}.json"

    markdown_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    json_path.write_text(
        json.dumps(experiment, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    return {
        "status": "success",
        "markdown_report": str(markdown_path),
        "json_report": str(json_path)
    }


def export_report_tool(experiment_id: int) -> dict:
    """Export a previously saved experiment report."""

    started = time.perf_counter()

    try:
        result = save_experiment_report(experiment_id)

        _record_execution(
            "file_saver",
            started,
            "success",
            f"Export experiment {experiment_id}"
        )

        return result

    except Exception as error:
        _record_execution(
            "file_saver",
            started,
            "failure",
            f"Export experiment {experiment_id}",
            str(error)
        )
        raise
