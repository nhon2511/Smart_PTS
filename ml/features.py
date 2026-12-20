"""Leak-free feature engineering for Predictive Test Selection.

Golden rule: For every commit t, ALL historical features (fail rates,
last failure distance, flip count, co-failure score) MUST be computed
strictly from commits strictly before t.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

FEATURE_COLUMNS = [
    "fail_rate_last_10",
    "fail_rate_last_30",
    "commits_since_last_fail",
    "avg_duration_ms",
    "flip_count",
    "num_files_changed",
    "lines_added",
    "lines_deleted",
    "diff_entropy",
    "touched_config_file",
    "exact_module_match",
    "path_distance",
    "co_failure_score",
]


def _extract_module(path: str) -> str:
    stem = Path(path).stem.lower()
    if stem.startswith("test_"):
        stem = stem[len("test_") :]
    if stem.endswith("_test"):
        stem = stem[: -len("_test")]
    if stem.endswith("_utils"):
        stem = stem[: -len("_utils")]
    return stem


def _path_distance(file_a: str, file_b: str) -> int:
    parts_a = Path(file_a).parts[:-1]
    parts_b = Path(file_b).parts[:-1]
    common = 0
    for pa, pb in zip(parts_a, parts_b):
        if pa == pb:
            common += 1
        else:
            break
    return (len(parts_a) - common) + (len(parts_b) - common)


def compute_pair_features(
    changed_files: list[str],
    lines_added: int,
    lines_deleted: int,
    is_config_changed: int,
    diff_entropy: float,
    test_id: str,
    test_file_path: str,
    test_history: list[int],
    duration_history: list[float],
    commits_since_last_fail: int,
    co_failure_counts: dict[tuple[str, str], int],
    file_touch_counts: dict[str, int],
) -> dict[str, float]:
    """Compute a single feature dict for a (commit, test_id) pair."""
    last_10 = test_history[-10:]
    last_30 = test_history[-30:]
    fail_rate_10 = sum(last_10) / len(last_10) if last_10 else 0.0
    fail_rate_30 = sum(last_30) / len(last_30) if last_30 else 0.0
    avg_dur = sum(duration_history[-20:]) / len(duration_history[-20:]) if duration_history else 0.0

    flips = 0
    for prev, curr in zip(last_30, last_30[1:]):
        if prev != curr:
            flips += 1

    test_mod = _extract_module(test_file_path)
    exact_match = int(any(_extract_module(f) == test_mod for f in changed_files)) if changed_files else 0
    min_dist = min((_path_distance(f, test_file_path) for f in changed_files), default=5)

    co_fail_scores = []
    for f in changed_files:
        touches = file_touch_counts.get(f, 0)
        if touches > 0:
            co_fail_scores.append(co_failure_counts.get((f, test_id), 0) / touches)
    co_failure_score = max(co_fail_scores, default=0.0)

    return {
        "fail_rate_last_10": round(fail_rate_10, 6),
        "fail_rate_last_30": round(fail_rate_30, 6),
        "commits_since_last_fail": float(commits_since_last_fail),
        "avg_duration_ms": round(avg_dur, 2),
        "flip_count": float(flips),
        "num_files_changed": float(len(changed_files)),
        "lines_added": float(lines_added),
        "lines_deleted": float(lines_deleted),
        "diff_entropy": round(diff_entropy if diff_entropy > 0 else math.log2(len(changed_files) + 1), 4),
        "touched_config_file": float(is_config_changed),
        "exact_module_match": float(exact_match),
        "path_distance": float(min_dist),
        "co_failure_score": round(co_failure_score, 6),
    }


def build_feature_rows_from_db(conn: Any) -> list[dict[str, Any]]:
    """Build time-ordered, leak-free feature rows from the SQLite database."""
    commits = conn.execute(
        """
        SELECT commit_sha, timestamp, files_changed_json, lines_added, lines_deleted,
               is_config_changed, diff_entropy
        FROM commits
        ORDER BY timestamp ASC, commit_sha ASC
        """
    ).fetchall()

    runs_by_commit: dict[str, list[Any]] = defaultdict(list)
    run_rows = conn.execute(
        """
        SELECT r.commit_sha, r.test_id, r.status, r.duration_ms, t.file_path
        FROM test_runs r
        JOIN test_cases t ON r.test_id = t.test_id
        ORDER BY r.id ASC
        """
    ).fetchall()
    for row in run_rows:
        runs_by_commit[row["commit_sha"]].append(row)

    history_by_test: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=30))
    duration_by_test: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=20))
    last_fail_idx: dict[str, int] = {}
    co_failure_counts: dict[tuple[str, str], int] = defaultdict(int)
    file_touch_counts: dict[str, int] = defaultdict(int)

    rows: list[dict[str, Any]] = []
    for commit_idx, c in enumerate(commits):
        sha = c["commit_sha"]
        commit_runs = runs_by_commit.get(sha, [])
        if not commit_runs:
            continue

        changed_files = json.loads(c["files_changed_json"])

        # Step 1: Compute features using ONLY past state (< commit_idx).
        for run in commit_runs:
            tid = run["test_id"]
            label = 1 if run["status"] == "fail" else 0
            commits_since_fail = commit_idx - last_fail_idx[tid] if tid in last_fail_idx else 999

            feats = compute_pair_features(
                changed_files=changed_files,
                lines_added=c["lines_added"],
                lines_deleted=c["lines_deleted"],
                is_config_changed=c["is_config_changed"],
                diff_entropy=c["diff_entropy"],
                test_id=tid,
                test_file_path=run["file_path"],
                test_history=list(history_by_test[tid]),
                duration_history=list(duration_by_test[tid]),
                commits_since_last_fail=commits_since_fail,
                co_failure_counts=co_failure_counts,
                file_touch_counts=file_touch_counts,
            )
            rows.append(
                {
                    "commit_sha": sha,
                    "commit_idx": commit_idx,
                    "timestamp": c["timestamp"],
                    "test_id": tid,
                    "duration_ms": float(run["duration_ms"]),
                    "label": label,
                    **feats,
                }
            )

        # Step 2: Update historical state AFTER generating features for this commit.
        for f in changed_files:
            file_touch_counts[f] += 1
        for run in commit_runs:
            tid = run["test_id"]
            failed = 1 if run["status"] == "fail" else 0
            history_by_test[tid].append(failed)
            duration_by_test[tid].append(float(run["duration_ms"]))
            if failed:
                last_fail_idx[tid] = commit_idx
                for f in changed_files:
                    co_failure_counts[(f, tid)] += 1

    return rows
