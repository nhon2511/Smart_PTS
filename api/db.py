"""SQLite database schema and connection helpers for Smart-PTS."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = Path(os.getenv("SMART_PTS_DB", PROJECT_ROOT / "data" / "smart_pts.db"))

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS commits (
    commit_sha TEXT PRIMARY KEY,
    author TEXT DEFAULT 'unknown',
    timestamp TEXT NOT NULL,
    files_changed_json TEXT NOT NULL,
    lines_added INTEGER DEFAULT 0,
    lines_deleted INTEGER DEFAULT 0,
    is_config_changed INTEGER DEFAULT 0,
    diff_entropy REAL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS test_cases (
    test_id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL,
    module_name TEXT NOT NULL,
    avg_duration_ms REAL DEFAULT 0.0,
    fail_rate_30d REAL DEFAULT 0.0,
    flakiness_score REAL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS test_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    commit_sha TEXT NOT NULL,
    test_id TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_ms REAL DEFAULT 0.0,
    error_hash TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (commit_sha) REFERENCES commits(commit_sha),
    FOREIGN KEY (test_id) REFERENCES test_cases(test_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    commit_sha TEXT NOT NULL,
    test_id TEXT NOT NULL,
    fail_prob REAL NOT NULL,
    rank INTEGER NOT NULL,
    selected INTEGER NOT NULL,
    actual_status TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_test_runs_commit ON test_runs(commit_sha);
CREATE INDEX IF NOT EXISTS idx_test_runs_test ON test_runs(test_id);
CREATE INDEX IF NOT EXISTS idx_predictions_commit ON predictions(commit_sha);
"""


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


@contextmanager
def get_connection(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
