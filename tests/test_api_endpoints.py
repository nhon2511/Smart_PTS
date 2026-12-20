"""Endpoint integration tests and API <-> pytest_pts contract tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main as api_main
from api.db import get_connection, init_db
from api.schemas import RankedTestItem, RankTestsResponse
from pytest_pts.logic import format_rank_explanation


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_path = tmp_path / "api_test.db"
    init_db(db_path)
    monkeypatch.setattr(api_main, "DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr(api_main, "_MODEL_OBJ", None)
    monkeypatch.setattr(api_main, "_MODEL_NAME", "heuristic")
    return TestClient(api_main.app)


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "model": "heuristic"}


def test_rank_report_metrics_and_flaky_flow(client: TestClient) -> None:
    # 1. Rank tests against empty DB using heuristic fallback
    rank_resp = client.post(
        "/rank-tests",
        json={
            "commit_sha": "sha1",
            "changed_files": ["src/auth.py"],
            "lines_added": 10,
            "lines_deleted": 2,
            "is_config_changed": False,
            "test_ids": ["tests/test_utils.py::test_u", "tests/test_auth.py::test_login"],
            "top_k_frac": 0.5,
        },
    )
    assert rank_resp.status_code == 200
    rank_data = rank_resp.json()
    assert rank_data["model_used"] == "heuristic"
    assert rank_data["total_tests"] == 2
    assert rank_data["selected_tests"] == 1
    assert rank_data["ranked_tests"][0]["test_id"] == "tests/test_auth.py::test_login"
    assert rank_data["ranked_tests"][0]["selected"] is True

    # 2. Report outcomes across 3 commits so flaky test flips appear
    statuses = ["pass", "fail", "pass"]
    for idx, auth_status in enumerate(statuses, start=1):
        sha = f"sha{idx}"
        rep = client.post(
            "/report-results",
            json={
                "commit_sha": sha,
                "author": "tester",
                "changed_files": ["src/auth.py"],
                "outcomes": [
                    {"test_id": "tests/test_auth.py::test_login", "status": auth_status, "duration_ms": 15.0},
                    {"test_id": "tests/test_utils.py::test_u", "status": "pass", "duration_ms": 5.0},
                ],
            },
        )
        assert rep.status_code == 200
        assert rep.json() == {"status": "recorded", "recorded_runs": 2}

    # 3. Verify predictions.actual_status was updated for sha1
    with get_connection(api_main.DEFAULT_DB_PATH) as conn:
        actual = conn.execute(
            "SELECT actual_status FROM predictions WHERE commit_sha = 'sha1' AND test_id = 'tests/test_auth.py::test_login'"
        ).fetchone()["actual_status"]
    assert actual == "pass"

    # 4. Verify metrics summary
    metrics_resp = client.get("/metrics/summary")
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.json()
    assert metrics["total_commits"] == 3
    assert metrics["total_test_cases"] == 2
    assert metrics["total_test_runs"] == 6
    assert metrics["overall_fail_rate"] == pytest.approx(1 / 6, abs=1e-4)

    # 5. Verify flaky detection
    flaky_resp = client.get("/tests/flaky?limit=5")
    assert flaky_resp.status_code == 200
    flaky_items = flaky_resp.json()
    assert len(flaky_items) == 1
    assert flaky_items[0]["test_id"] == "tests/test_auth.py::test_login"
    assert flaky_items[0]["flips"] == 2
    assert flaky_items[0]["flakiness_score"] == 1.0


def test_contract_rank_response_matches_pytest_pts_formatter() -> None:
    response = RankTestsResponse(
        commit_sha="contract1",
        model_used="heuristic",
        total_tests=2,
        selected_tests=1,
        ranked_tests=[
            RankedTestItem(test_id="tests/test_auth.py::test_login", fail_prob=0.8123, rank=1, selected=True),
            RankedTestItem(test_id="tests/test_utils.py::test_u", fail_prob=0.05, rank=2, selected=False),
        ],
    )
    payload = response.model_dump()
    output = format_rank_explanation(
        payload["ranked_tests"],
        limit=10,
        model_used=payload["model_used"],
    )
    assert "Ranking explanation (model=heuristic, showing 2/2):" in output
    assert "#1 [RUN ] p=0.8123 tests/test_auth.py::test_login" in output
    assert "#2 [SKIP] p=0.0500 tests/test_utils.py::test_u" in output
