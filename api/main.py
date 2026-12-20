"""FastAPI inference and feedback API for Smart-PTS."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from api.db import DEFAULT_DB_PATH, get_connection, init_db
from api.schemas import (
    FlakyTestItem,
    MetricsSummaryResponse,
    ModelVersionEntry,
    RankTestsRequest,
    RankTestsResponse,
    ReportResultsRequest,
    ReportResultsResponse,
)
from ml.artifacts_history import load_model_history
from api.service import (
    build_ranked_items,
    compute_diff_entropy,
    compute_flaky_tests,
    compute_overall_fail_rate,
    score_feature_rows,
    extract_test_file_and_module,
)
from ml.features import compute_pair_features

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "ml" / "artifacts"

app = FastAPI(
    title="Smart-PTS API",
    version="0.1.0",
    description="Predictive Test Selection & Prioritization service for pytest CI/CD.",
)

_MODEL_OBJ: Any = None
_MODEL_NAME: str = "heuristic"


def _load_model() -> None:
    global _MODEL_OBJ, _MODEL_NAME
    model_path = ARTIFACTS_DIR / "model.pkl"
    meta_path = ARTIFACTS_DIR / "metadata.json"
    if not model_path.exists():
        _MODEL_OBJ = None
        _MODEL_NAME = "heuristic"
        return
    try:
        import joblib

        _MODEL_OBJ = joblib.load(model_path)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            _MODEL_NAME = meta.get("best_model", "trained_model")
        else:
            _MODEL_NAME = "trained_model"
    except Exception:
        _MODEL_OBJ = None
        _MODEL_NAME = "heuristic"


@app.on_event("startup")
def on_startup() -> None:
    init_db(DEFAULT_DB_PATH)
    _load_model()


def _load_historical_state(conn: Any, changed_files: list[str]) -> tuple[dict, dict, dict, dict, dict, int]:
    total_commits = conn.execute("SELECT COUNT(*) FROM commits").fetchone()[0]

    history: dict[str, list[int]] = defaultdict(list)
    durations: dict[str, list[float]] = defaultdict(list)
    last_fail_seen: dict[str, int] = {}

    rows = conn.execute(
        """
        SELECT test_id, status, duration_ms
        FROM test_runs
        ORDER BY id DESC
        LIMIT 5000
        """
    ).fetchall()
    # Reverse so histories are chronological (oldest -> newest).
    for idx, row in enumerate(reversed(rows)):
        tid = row["test_id"]
        failed = 1 if row["status"] == "fail" else 0
        history[tid].append(failed)
        durations[tid].append(float(row["duration_ms"]))
        if failed:
            last_fail_seen[tid] = idx

    co_fail: dict[tuple[str, str], int] = defaultdict(int)
    file_touches: dict[str, int] = defaultdict(int)
    if changed_files:
        commit_rows = conn.execute(
            "SELECT commit_sha, files_changed_json FROM commits ORDER BY timestamp DESC LIMIT 200"
        ).fetchall()
        changed_set = set(changed_files)
        sha_to_files: dict[str, list[str]] = {}
        for cr in commit_rows:
            files = [f for f in json.loads(cr["files_changed_json"]) if f in changed_set]
            if files:
                sha_to_files[cr["commit_sha"]] = files
                for f in files:
                    file_touches[f] += 1
        if sha_to_files:
            placeholders = ",".join("?" for _ in sha_to_files)
            failed_runs = conn.execute(
                f"SELECT commit_sha, test_id FROM test_runs WHERE status = 'fail' AND commit_sha IN ({placeholders})",
                tuple(sha_to_files.keys()),
            ).fetchall()
            for fr in failed_runs:
                for f in sha_to_files.get(fr["commit_sha"], []):
                    co_fail[(f, fr["test_id"])] += 1

    return history, durations, last_fail_seen, co_fail, file_touches, max(total_commits, 1)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": _MODEL_NAME}


@app.post("/rank-tests", response_model=RankTestsResponse)
def rank_tests(req: RankTestsRequest) -> RankTestsResponse:
    now = datetime.now(timezone.utc).isoformat()
    diff_entropy = compute_diff_entropy(req.changed_files)

    with get_connection(DEFAULT_DB_PATH) as conn:
        history, durations, last_fail_seen, co_fail, file_touches, _ = _load_historical_state(
            conn, req.changed_files
        )
        max_idx = max(last_fail_seen.values(), default=0)

        feature_rows: list[dict[str, float]] = []
        for tid in req.test_ids:
            file_path, _ = extract_test_file_and_module(tid)
            since_fail = (max_idx - last_fail_seen[tid]) if tid in last_fail_seen else 999
            feats = compute_pair_features(
                changed_files=req.changed_files,
                lines_added=req.lines_added,
                lines_deleted=req.lines_deleted,
                is_config_changed=int(req.is_config_changed),
                diff_entropy=diff_entropy,
                test_id=tid,
                test_file_path=file_path,
                test_history=history.get(tid, []),
                duration_history=durations.get(tid, []),
                commits_since_last_fail=since_fail,
                co_failure_counts=co_fail,
                file_touch_counts=file_touches,
            )
            feature_rows.append(feats)

        probs = score_feature_rows(feature_rows, model=_MODEL_OBJ)
        ranked_items = build_ranked_items(req.test_ids, probs, req.top_k_frac)

        for item in ranked_items:
            conn.execute(
                """
                INSERT INTO predictions (commit_sha, test_id, fail_prob, rank, selected, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (req.commit_sha, item.test_id, item.fail_prob, item.rank, int(item.selected), now),
            )

    return RankTestsResponse(
        commit_sha=req.commit_sha,
        model_used=_MODEL_NAME,
        total_tests=len(ranked_items),
        selected_tests=sum(1 for item in ranked_items if item.selected),
        ranked_tests=ranked_items,
    )


@app.post("/report-results", response_model=ReportResultsResponse)
def report_results(req: ReportResultsRequest) -> ReportResultsResponse:
    now = datetime.now(timezone.utc).isoformat()
    diff_entropy = round(compute_diff_entropy(req.changed_files), 4)

    with get_connection(DEFAULT_DB_PATH) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO commits
            (commit_sha, author, timestamp, files_changed_json, lines_added, lines_deleted,
             is_config_changed, diff_entropy)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                req.commit_sha,
                req.author,
                now,
                json.dumps(req.changed_files),
                req.lines_added,
                req.lines_deleted,
                int(req.is_config_changed),
                diff_entropy,
            ),
        )

        for outcome in req.outcomes:
            file_path, module_name = extract_test_file_and_module(outcome.test_id)
            conn.execute(
                """
                INSERT OR IGNORE INTO test_cases (test_id, file_path, module_name, avg_duration_ms)
                VALUES (?, ?, ?, ?)
                """,
                (outcome.test_id, file_path, module_name, outcome.duration_ms),
            )
            conn.execute(
                """
                INSERT INTO test_runs (commit_sha, test_id, status, duration_ms, error_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (req.commit_sha, outcome.test_id, outcome.status, outcome.duration_ms, outcome.error_hash, now),
            )
            conn.execute(
                """
                UPDATE predictions
                SET actual_status = ?
                WHERE commit_sha = ? AND test_id = ?
                """,
                (outcome.status, req.commit_sha, outcome.test_id),
            )

    return ReportResultsResponse(status="recorded", recorded_runs=len(req.outcomes))


@app.get("/metrics/summary", response_model=MetricsSummaryResponse)
def metrics_summary() -> MetricsSummaryResponse:
    with get_connection(DEFAULT_DB_PATH) as conn:
        total_commits = conn.execute("SELECT COUNT(*) FROM commits").fetchone()[0]
        total_tests = conn.execute("SELECT COUNT(*) FROM test_cases").fetchone()[0]
        total_runs = conn.execute("SELECT COUNT(*) FROM test_runs").fetchone()[0]
        total_fails = conn.execute("SELECT COUNT(*) FROM test_runs WHERE status = 'fail'").fetchone()[0]

    return MetricsSummaryResponse(
        total_commits=total_commits,
        total_test_cases=total_tests,
        total_test_runs=total_runs,
        overall_fail_rate=compute_overall_fail_rate(total_fails, total_runs),
        model_loaded=_MODEL_NAME,
    )


@app.get("/tests/flaky", response_model=list[FlakyTestItem])
def flaky_tests(limit: int = 10) -> list[FlakyTestItem]:
    with get_connection(DEFAULT_DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT test_id, status
            FROM test_runs
            ORDER BY id DESC
            LIMIT 5000
            """
        ).fetchall()

    hist: dict[str, list[int]] = defaultdict(list)
    for row in reversed(rows):
        hist[row["test_id"]].append(1 if row["status"] == "fail" else 0)

    return compute_flaky_tests(hist, limit=limit)


@app.get("/models/history", response_model=list[ModelVersionEntry])
def models_history(limit: int = 20) -> list[ModelVersionEntry]:
    entries = load_model_history(
        ARTIFACTS_DIR / "model_history.json",
        fallback_metadata_path=ARTIFACTS_DIR / "metadata.json",
        limit=limit,
    )
    return [ModelVersionEntry(**entry) for entry in entries]
