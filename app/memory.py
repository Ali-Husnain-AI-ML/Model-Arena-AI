
import sqlite3
import json

from pathlib import Path
from datetime import datetime


# Database location
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DB_PATH = PROJECT_ROOT / "database" / "model_arena.db"


def initialize_database():
    """Create the experiment history database."""

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT NOT NULL,
                target_column TEXT NOT NULL,
                best_model TEXT NOT NULL,
                train_size INTEGER,
                test_size INTEGER,
                leaderboard_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.commit()


def save_experiment(
    dataset_name: str,
    target_column: str,
    results: dict
) -> int:
    """Save a completed ML experiment."""

    initialize_database()

    leaderboard = results["leaderboard"]

    leaderboard_json = json.dumps(leaderboard)

    with sqlite3.connect(DB_PATH) as connection:

        cursor = connection.execute("""
            INSERT INTO experiments (
                dataset_name,
                target_column,
                best_model,
                train_size,
                test_size,
                leaderboard_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            dataset_name,
            target_column,
            results["winner"],
            results["train_size"],
            results["test_size"],
            leaderboard_json,
            datetime.now().isoformat(timespec="seconds")
        ))

        connection.commit()

        return cursor.lastrowid


def get_recent_experiments(limit: int = 10) -> list:
    """Retrieve the latest saved experiments."""

    initialize_database()

    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Limit must be a positive integer.")

    with sqlite3.connect(DB_PATH) as connection:

        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT *
            FROM experiments
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

        experiments = []

        for row in rows:

            item = dict(row)

            item["leaderboard"] = json.loads(
                item.pop("leaderboard_json")
            )

            experiments.append(item)

        return experiments



def delete_experiment(experiment_id: int) -> bool:
    """Delete one experiment from local history."""
    initialize_database()
    with sqlite3.connect(DB_PATH) as connection:
        cursor = connection.execute(
            "DELETE FROM experiments WHERE id = ?",
            (experiment_id,)
        )
        connection.commit()
        return cursor.rowcount > 0


def delete_all_experiments() -> int:
    """Clear all experiment history without deleting datasets or reports."""
    initialize_database()
    with sqlite3.connect(DB_PATH) as connection:
        cursor = connection.execute("DELETE FROM experiments")
        connection.commit()
        return cursor.rowcount
