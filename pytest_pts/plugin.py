"""pytest plugin that prioritizes/selects tests via Smart-PTS API.

Usage:
    pytest --pts-url=http://127.0.0.1:8000 --pts-top-k=0.3
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

CONFIG_FILENAMES = {"pyproject.toml", "requirements.txt", "Dockerfile"}


def _git_cmd(args: list[str]) -> str:
    try:
        out = subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return ""


def _collect_git_context() -> dict[str, Any]:
    sha = _git_cmd(["rev-parse", "--short=12", "HEAD"]) or "local-uncommitted"
    changed_raw = _git_cmd(["diff", "--name-only", "HEAD~1", "HEAD"])
    if not changed_raw:
        changed_raw = _git_cmd(["diff", "--name-only"])
    changed_files = [line.strip() for line in changed_raw.splitlines() if line.strip()]

    numstat_raw = _git_cmd(["diff", "--numstat", "HEAD~1", "HEAD"])
    lines_added = 0
    lines_deleted = 0
    for line in numstat_raw.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            if parts[0].isdigit():
                lines_added += int(parts[0])
            if parts[1].isdigit():
                lines_deleted += int(parts[1])

    is_config = any(Path(f).name in CONFIG_FILENAMES for f in changed_files)
    return {
        "commit_sha": sha,
        "changed_files": changed_files,
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "is_config_changed": is_config,
    }


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("smart-pts", "Predictive Test Selection options")
    group.addoption(
        "--pts-url",
        action="store",
        default=os.getenv("SMART_PTS_URL", ""),
        help="Smart-PTS API base URL (e.g. http://127.0.0.1:8000). Disabled if empty.",
    )
    group.addoption(
        "--pts-top-k",
        action="store",
        type=float,
        default=1.0,
        help="Fraction of highest-risk tests to run (0 < k <= 1.0). Default 1.0 (prioritize only).",
    )
    group.addoption(
        "--pts-report",
        action="store_true",
        default=False,
        help="Report test outcomes back to Smart-PTS API after the session finishes.",
    )


def pytest_configure(config: pytest.Config) -> None:
    config._smart_pts_outcomes = {}  # type: ignore[attr-defined]
    config._smart_pts_context = {}  # type: ignore[attr-defined]


def pytest_collection_modifyitems(session: pytest.Session, config: pytest.Config, items: list[pytest.Item]) -> None:
    pts_url = (config.getoption("--pts-url") or "").rstrip("/")
    if not pts_url or not items:
        return

    top_k = float(config.getoption("--pts-top-k"))
    ctx = _collect_git_context()
    config._smart_pts_context = ctx  # type: ignore[attr-defined]

    payload = {
        **ctx,
        "test_ids": [item.nodeid for item in items],
        "top_k_frac": top_k,
    }

    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(f"{pts_url}/rank-tests", json=payload)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        # Graceful fallback: never break CI if the prediction service is down.
        print(f"\n[smart-pts] API unreachable ({exc}); running full suite in default order.")
        return

    rank_map = {entry["test_id"]: entry for entry in data.get("ranked_tests", [])}
    items.sort(key=lambda item: rank_map.get(item.nodeid, {}).get("rank", 10**9))

    if top_k < 1.0:
        selected: list[pytest.Item] = []
        deselected: list[pytest.Item] = []
        for item in items:
            entry = rank_map.get(item.nodeid, {})
            if entry.get("selected", True):
                selected.append(item)
            else:
                deselected.append(item)
        if deselected:
            config.hook.pytest_deselected(items=deselected)
            items[:] = selected

    print(
        f"\n[smart-pts] model={data.get('model_used')} "
        f"selected={len(items)}/{data.get('total_tests')} (top_k={top_k})"
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]):
    outcome = yield
    report = outcome.get_result()
    if report.when != "call":
        return

    outcomes = getattr(item.config, "_smart_pts_outcomes", None)
    if outcomes is None:
        return

    if report.passed:
        status = "pass"
        err_hash = None
    elif report.failed:
        status = "fail"
        err_text = str(report.longrepr)[:500]
        err_hash = hashlib.md5(err_text.encode("utf-8", errors="ignore")).hexdigest()[:10]
    else:
        status = "skip"
        err_hash = None

    outcomes[item.nodeid] = {
        "test_id": item.nodeid,
        "status": status,
        "duration_ms": round(report.duration * 1000.0, 2),
        "error_hash": err_hash,
    }


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    config = session.config
    pts_url = (config.getoption("--pts-url") or "").rstrip("/")
    if not pts_url or not config.getoption("--pts-report"):
        return

    outcomes_map = getattr(config, "_smart_pts_outcomes", {})
    if not outcomes_map:
        return

    ctx = getattr(config, "_smart_pts_context", None) or _collect_git_context()
    payload = {
        **ctx,
        "author": os.getenv("GITHUB_ACTOR", "local"),
        "outcomes": list(outcomes_map.values()),
    }

    try:
        with httpx.Client(timeout=5.0) as client:
            client.post(f"{pts_url}/report-results", json=payload).raise_for_status()
        print(f"\n[smart-pts] Reported {len(outcomes_map)} test outcomes to {pts_url}.")
    except Exception as exc:
        print(f"\n[smart-pts] Failed to report outcomes ({exc}).")
