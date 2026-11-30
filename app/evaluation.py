
import json
from pathlib import Path
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parent.parent

LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "agent_evaluations.jsonl"


def log_agent_event(
    selected_tool: str,
    status: str,
    duration_ms: float,
    error: str = "",
    request_summary: str = ""
) -> dict:
    """
    Record one agent tool execution event.
    """

    if status not in {"success", "failure"}:
        raise ValueError(
            "Status must be success or failure."
        )

    if duration_ms < 0:
        raise ValueError(
            "Execution duration cannot be negative."
        )

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    event = {
        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),
        "selected_tool": selected_tool,
        "status": status,
        "duration_ms": round(float(duration_ms), 2),
        "error": error,
        "request_summary": request_summary
    }

    with LOG_FILE.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(event, ensure_ascii=False) + "\n"
        )

    return event


def get_recent_events(limit: int = 20) -> list:
    """Retrieve recent agent execution events."""

    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Limit must be a positive integer.")

    if not LOG_FILE.exists():
        return []

    events = []

    with LOG_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                events.append(json.loads(line))

    return events[-limit:][::-1]


def get_evaluation_summary() -> dict:
    """Calculate basic agent execution statistics."""

    events = get_recent_events(limit=100000)

    total = len(events)

    successful = sum(
        event["status"] == "success"
        for event in events
    )

    failed = total - successful

    success_rate = (
        round(successful / total * 100, 2)
        if total else 0.0
    )

    return {
        "total_executions": total,
        "successful_executions": successful,
        "failed_executions": failed,
        "success_rate": success_rate
    }
