"""Deterministic unit tests for api/service.py, api/schemas.py, and api/db.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from api.db import get_connection, init_db
from api.schemas import RankTestsRequest, ReportResultsRequest, TestOutcomeItem
from api.service import (
    build_ranked_items,
    compute_diff_entropy,
    compute_flaky_tests,
    compute_heuristic_prob,
    compute_overall_fail_rate,
    score_feature_rows,
    extract_test_file_and_module,
)


def test_extract_test_file_and_module_normalization() -> None:
    assert extract_test_file_and_module("tests/test_auth.py::test_login") == ("tests/test_auth.py", "auth")
    assert extract_test_file_and_module("tests/payment_test.py::test_charge") == ("tests/payment_test.py", "payment")
    assert extract_test_file_and_module("tests/core.py::test_ok") == ("tests/core.py", "core")


def test_compute_diff_entropy() -> None:
    assert compute_diff_entropy([]) == 0.0
    assert compute_diff_entropy(["a.py"]) == pytest.approx(1.0)
    assert compute_diff_entropy(["a.py", "b.py", "c.py"]) == pytest.approx(2.0)


def test_compute_heuristic_prob_clamps_bounds() -> None:
    low = compute_heuristic_prob(
        {
            "exact_module_match": 0.0,
            "co_failure_score": 0.0,
            "fail_rate_last_10": 0.0,
            "touched_config_file": 0.0,
        }
    )
    high = compute_heuristic_prob(
        {
            "exact_module_match": 1.0,
            "co_failure_score": 1.0,
            "fail_rate_last_10": 1.0,
            "touched_config_file": 1.0,
        }
    )
    mid = compute_heuristic_prob(
        {
            "exact_module_match": 1.0,
            "co_failure_score": 0.5,
            "fail_rate_last_10": 0.0,
            "touched_config_file": 0.0,
        }
    )
    assert low == 0.01
    assert high == 0.99
    assert mid == pytest.approx(0.60)


def test_score_feature_rows_empty_and_fallback() -> None:
    assert score_feature_rows([]) == []
    rows = [
        {
            "exact_module_match": 1.0,
            "co_failure_score": 0.0,
            "fail_rate_last_10": 0.0,
            "touched_config_file": 0.0,
        }
    ]
    assert score_feature_rows(rows, model=None) == [pytest.approx(0.45)]


def test_build_ranked_items_orders_and_selects_top_k() -> None:
    ranked = build_ranked_items(["t_low", "t_high", "t_mid"], [0.1, 0.9, 0.5], top_k_frac=0.5)
    assert [item.test_id for item in ranked] == ["t_high", "t_mid", "t_low"]
    assert [item.rank for item in ranked] == [1, 2, 3]
    assert [item.selected for item in ranked] == [True, True, False]
    assert ranked[0].fail_prob == 0.9

    assert build_ranked_items([], [], top_k_frac=0.5) == []


def test_compute_overall_fail_rate() -> None:
    assert compute_overall_fail_rate(0, 0) == 0.0
    assert compute_overall_fail_rate(1, 3) == 0.3333


def test_compute_flaky_tests_ranks_and_filters() -> None:
    history = {
        "stable_pass": [0, 0, 0, 0],
        "too_short": [0, 1],
        "mild_flaky": [0, 0, 1, 1],  # 1 flip / 3 transitions = 0.3333
        "very_flaky": [0, 1, 0, 1],  # 3 flips / 3 transitions = 1.0
    }
    items = compute_flaky_tests(history, limit=5)
    assert [item.test_id for item in items] == ["very_flaky", "mild_flaky"]
    assert items[0].flakiness_score == 1.0
    assert items[0].flips == 3
    assert items[1].flakiness_score == 0.3333

    assert compute_flaky_tests(history, limit=1) == [items[0]]
    assert compute_flaky_tests(history, limit=0) == []


def test_schemas_validate_boundaries() -> None:
    with pytest.raises(ValidationError):
        RankTestsRequest(commit_sha="abc", test_ids=["t1"], top_k_frac=0.0)
    with pytest.raises(ValidationError):
        RankTestsRequest(commit_sha="abc", test_ids=["t1"], top_k_frac=1.5)
    with pytest.raises(ValidationError):
        TestOutcomeItem(test_id="t1", status="broken")  # type: ignore[arg-type]

    req = ReportResultsRequest(
        commit_sha="abc123",
        outcomes=[TestOutcomeItem(test_id="t1", status="pass", duration_ms=12.5)],
    )
    assert req.author == "ci"


def test_db_init_and_rollback(tmp_path: Path) -> None:
    db_path = tmp_path / "test_smart_pts.db"
    init_db(db_path)

    with get_connection(db_path) as conn:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
    assert {"commits", "test_cases", "test_runs", "predictions"} <= tables

    with pytest.raises(RuntimeError):
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO commits (commit_sha, author, timestamp, files_changed_json)
                VALUES ('rollback_sha', 'dev', '2026-12-20T00:00:00Z', '[]')
                """
            )
            raise RuntimeError("force rollback")

    with get_connection(db_path) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM commits WHERE commit_sha = 'rollback_sha'"
        ).fetchone()[0]
    assert count == 0
