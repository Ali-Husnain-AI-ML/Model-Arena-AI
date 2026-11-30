from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent import run_agent
from app.dataset_inspector import inspect_dataframe
from app.evaluation import get_evaluation_summary, get_recent_events
from app.memory import delete_all_experiments, delete_experiment, get_recent_experiments
from app.tools import export_report_tool


PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
MODEL_NAME = "gemma3:4b"

app = FastAPI(
    title="Model Arena AI API",
    version="1.0.0",
    description="React dashboard API for the local Model Arena AI agent.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


class InspectRequest(BaseModel):
    dataset_path: str
    target_column: str | None = None


class TournamentRequest(BaseModel):
    dataset_path: str
    target_column: str
    drop_columns: list[str] = Field(default_factory=list)


def _resolve_project_file(relative_path: str) -> Path:
    """Resolve a project-relative path and prevent path traversal."""
    candidate = (PROJECT_ROOT / relative_path).resolve()
    try:
        candidate.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid project file path.") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Dataset file was not found.")
    if candidate.suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="Only CSV datasets are supported.")
    return candidate


def _json_safe_dataframe_preview(df: pd.DataFrame) -> list[dict[str, Any]]:
    # pandas JSON serialization converts numpy/pandas scalar values to JSON-safe types.
    return json.loads(df.head(8).to_json(orient="records", date_format="iso"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    ollama_available = False
    model_available = False
    try:
        response = httpx.get(OLLAMA_TAGS_URL, timeout=1.8)
        response.raise_for_status()
        ollama_available = True
        models = response.json().get("models", [])
        model_available = any(
            item.get("name", "").split(":")[0] == MODEL_NAME.split(":")[0]
            and item.get("name", "").endswith(":4b")
            for item in models
        )
    except Exception:
        pass

    return {
        "status": "online",
        "ollama": ollama_available and model_available,
        "ollama_service": ollama_available,
        "model": MODEL_NAME,
    }


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    history = get_recent_experiments(limit=1000)
    evaluation = get_evaluation_summary()
    model_count = sum(len(item.get("leaderboard", [])) for item in history)
    latest = history[0] if history else None

    return {
        "total_experiments": len(history),
        "models_evaluated": model_count,
        "success_rate": evaluation.get("success_rate", 0),
        "latest_best_model": latest.get("best_model") if latest else None,
        "recent_experiments": history[:8],
    }


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = file.filename or "dataset.csv"
    if Path(filename).suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="Please upload a CSV file.")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV file exceeds the 25 MB upload limit.")

    safe_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(filename).stem).strip("_") or "dataset"
    stored_name = f"{safe_stem}_{uuid.uuid4().hex[:8]}.csv"
    destination = UPLOAD_DIR / stored_name
    destination.write_bytes(content)

    try:
        df = pd.read_csv(destination)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="CSV contains no usable rows or columns.")

    return {
        "dataset_path": destination.relative_to(PROJECT_ROOT).as_posix(),
        "filename": filename,
        "rows": int(len(df)),
        "columns": [str(column) for column in df.columns],
        "preview": _json_safe_dataframe_preview(df),
    }


@app.post("/api/datasets/inspect")
def inspect_dataset(payload: InspectRequest) -> dict[str, Any]:
    path = _resolve_project_file(payload.dataset_path)
    try:
        df = pd.read_csv(path)
        report = inspect_dataframe(df, target_column=payload.target_column)
        return {"dataset_name": path.name, "report": report}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Dataset inspection failed: {exc}") from exc


@app.post("/api/experiments/run")
def run_tournament(payload: TournamentRequest) -> dict[str, Any]:
    path = _resolve_project_file(payload.dataset_path)
    try:
        agent_result = run_agent(
            user_request=(
                "Run a classification model tournament on the uploaded dataset. "
                "Train the available baseline models, compare their metrics, "
                "save the experiment and generate its report."
            ),
            dataset_path=path.relative_to(PROJECT_ROOT).as_posix(),
            target_column=payload.target_column,
            drop_columns=payload.drop_columns,
        )
        if agent_result.get("error"):
            raise HTTPException(status_code=400, detail=agent_result["error"])

        result = agent_result.get("result")
        if not isinstance(result, dict) or not result.get("leaderboard"):
            raise HTTPException(
                status_code=502,
                detail="The agent completed without returning a tournament leaderboard.",
            )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Tournament failed: {exc}") from exc


@app.get("/api/history")
def history(limit: int = 50) -> list[dict[str, Any]]:
    limit = max(1, min(limit, 1000))
    return get_recent_experiments(limit=limit)


@app.delete("/api/history/{experiment_id}")
def delete_history_item(experiment_id: int) -> dict[str, Any]:
    if experiment_id < 1:
        raise HTTPException(status_code=400, detail="Invalid experiment ID.")

    if not delete_experiment(experiment_id):
        raise HTTPException(status_code=404, detail="Experiment not found.")

    return {"message": f"Experiment #{experiment_id} deleted."}


@app.delete("/api/history")
def clear_history() -> dict[str, Any]:
    deleted_count = delete_all_experiments()
    return {
        "message": "Experiment history cleared.",
        "deleted_count": deleted_count,
    }


@app.get("/api/monitoring")
def monitoring() -> dict[str, Any]:
    return {
        "summary": get_evaluation_summary(),
        "events": get_recent_events(limit=100),
    }


@app.get("/api/reports")
def reports() -> list[dict[str, Any]]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    files = []
    for path in sorted(REPORT_DIR.iterdir(), key=lambda item: item.stat().st_mtime, reverse=True):
        if not path.is_file() or path.suffix.lower() not in {".md", ".json"}:
            continue
        files.append({
            "name": path.name,
            "size": path.stat().st_size,
            "modified_at": pd.Timestamp(path.stat().st_mtime, unit="s").isoformat(),
            "download_url": f"/api/reports/{path.name}",
        })
    return files


@app.get("/api/reports/{filename}")
def download_report(filename: str):
    from fastapi.responses import FileResponse

    safe_name = Path(filename).name
    path = REPORT_DIR / safe_name
    if not path.is_file() or path.suffix.lower() not in {".md", ".json"}:
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(path, filename=safe_name)


@app.post("/api/reports/export/{experiment_id}")
def export_report(experiment_id: int) -> dict[str, Any]:
    try:
        return export_report_tool(experiment_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
