"""Data collection helpers for Smart-PTS.

Supports two modes:
1. `synthetic`: Generate realistic commit/test history into SQLite so you can
   run and verify the full ML pipeline immediately on Day 1.
2. `git`: Walk a real local Git repository with PyDriller and record commit metadata.
   (Hook in `pytest --junitxml=...` execution per commit to collect real outcomes.)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from api.db import DEFAULT_DB_PATH, get_connection, init_db

MODULES = ["auth", "users", "orders", "payments", "inventory", "notifications"]
CONFIG_FILES = ["pyproject.toml", "requirements.txt", "Dockerfile"]


def _make_test_catalog(tests_per_module: int = 8) -> list[dict]:
    catalog: list[dict] = []
    rng = random.Random(42)
    for module in MODULES:
        for i in range(tests_per_module):
            is_slow = i == tests_per_module - 1
            base_duration = rng.uniform(1200, 3500) if is_slow else rng.uniform(80, 450)
            catalog.append(
                {
                    "test_id": f"tests/test_{module}.py::test_{module}_case_{i}",
                    "file_path": f"tests/test_{module}.py",
                    "module_name": module,
                    "base_duration_ms": base_duration,
                }
            )
    return catalog


def generate_synthetic_dataset(
    db_path: Path = DEFAULT_DB_PATH,
    num_commits: int = 120,
    tests_per_module: int = 8,
    seed: int = 42,
) -> dict[str, int]:
    """Populate SQLite DB with realistic commit/test execution history."""
    rng = random.Random(seed)
    init_db(db_path)

    catalog = _make_test_catalog(tests_per_module)
    # Mark 2 tests as mildly flaky so dashboard & features can detect them.
    flaky_ids = {catalog[3]["test_id"], catalog[17]["test_id"]}

    start_time = datetime.now(timezone.utc) - timedelta(days=num_commits)
    total_runs = 0
    total_failures = 0

    with get_connection(db_path) as conn:
        for test in catalog:
            conn.execute(
                """
                INSERT OR IGNORE INTO test_cases (test_id, file_path, module_name, avg_duration_ms)
                VALUES (?, ?, ?, ?)
                """,
                (test["test_id"], test["file_path"], test["module_name"], test["base_duration_ms"]),
            )

        for idx in range(num_commits):
            ts = (start_time + timedelta(days=idx)).isoformat()
            sha = hashlib.sha1(f"synthetic-commit-{idx}-{seed}".encode()).hexdigest()[:12]
            author = rng.choice(["alice", "bob", "charlie", "diana"])

            touched_modules = rng.sample(MODULES, k=rng.choice([1, 1, 1, 2]))
            changed_files = [f"src/{m}.py" for m in touched_modules]
            if rng.random() < 0.15:
                changed_files.append(f"src/{touched_modules[0]}_utils.py")
            is_config = 1 if rng.random() < 0.08 else 0
            if is_config:
                changed_files.append(rng.choice(CONFIG_FILES))

            lines_added = rng.randint(5, 180)
            lines_deleted = rng.randint(0, 90)
            diff_entropy = round(math.log2(len(changed_files) + 1) * rng.uniform(0.6, 1.0), 4)

            conn.execute(
                """
                INSERT OR REPLACE INTO commits
                (commit_sha, author, timestamp, files_changed_json, lines_added, lines_deleted,
                 is_config_changed, diff_entropy)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sha,
                    author,
                    ts,
                    json.dumps(changed_files),
                    lines_added,
                    lines_deleted,
                    is_config,
                    diff_entropy,
                ),
            )

            # Inject a realistic probability that changing a module breaks related tests.
            bug_commit = rng.random() < 0.35
            for test in catalog:
                module_hit = test["module_name"] in touched_modules
                fail_prob = 0.005
                if bug_commit and module_hit:
                    fail_prob += 0.22 + 0.001 * lines_added
                if is_config and bug_commit:
                    fail_prob += 0.08
                if test["test_id"] in flaky_ids:
                    fail_prob += 0.12

                status = "fail" if rng.random() < min(fail_prob, 0.9) else "pass"
                duration = round(test["base_duration_ms"] * rng.uniform(0.85, 1.2), 2)
                err_hash = hashlib.md5(f"{test['test_id']}-{status}".encode()).hexdigest()[:10] if status == "fail" else None

                conn.execute(
                    """
                    INSERT INTO test_runs (commit_sha, test_id, status, duration_ms, error_hash, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (sha, test["test_id"], status, duration, err_hash, ts),
                )
                total_runs += 1
                if status == "fail":
                    total_failures += 1

    return {
        "commits": num_commits,
        "test_cases": len(catalog),
        "test_runs": total_runs,
        "failures": total_failures,
    }


def collect_git_commits(repo_path: str, db_path: Path = DEFAULT_DB_PATH, max_commits: int = 100) -> int:
    """Ingest commit metadata from a real Git repository using PyDriller."""
    try:
        from pydriller import Repository
    except ImportError as exc:
        raise RuntimeError("Install optional ML dependencies first: pip install -e '.[ml]'") from exc

    init_db(db_path)
    inserted = 0
    with get_connection(db_path) as conn:
        for commit in Repository(repo_path).traverse_commits():
            if inserted >= max_commits:
                break
            files = [mf.new_path or mf.old_path for mf in commit.modified_files if (mf.new_path or mf.old_path)]
            lines_added = sum(mf.added_lines for mf in commit.modified_files)
            lines_deleted = sum(mf.deleted_lines for mf in commit.modified_files)
            is_config = int(any(Path(f).name in CONFIG_FILES for f in files))
            diff_entropy = round(math.log2(len(files) + 1), 4) if files else 0.0

            conn.execute(
                """
                INSERT OR IGNORE INTO commits
                (commit_sha, author, timestamp, files_changed_json, lines_added, lines_deleted,
                 is_config_changed, diff_entropy)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    commit.hash[:12],
                    commit.author.name if commit.author else "unknown",
                    commit.committer_date.astimezone(timezone.utc).isoformat(),
                    json.dumps(files),
                    lines_added,
                    lines_deleted,
                    is_config,
                    diff_entropy,
                ),
            )
            inserted += 1
    return inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect commit/test history for Smart-PTS.")
    parser.add_argument("--mode", choices=["synthetic", "git"], default="synthetic")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--commits", type=int, default=120)
    parser.add_argument("--repo", type=str, default=".", help="Path to Git repo (for --mode git)")
    args = parser.parse_args()

    if args.mode == "synthetic":
        summary = generate_synthetic_dataset(db_path=args.db, num_commits=args.commits)
        print(f"Generated synthetic dataset at {args.db}: {summary}")
    else:
        count = collect_git_commits(repo_path=args.repo, db_path=args.db, max_commits=args.commits)
        print(f"Ingested {count} commits from {args.repo} into {args.db}")


if __name__ == "__main__":
    main()
