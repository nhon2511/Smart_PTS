"""Deterministic unit tests for Smart-PTS pytest plugin logic and hooks."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from pytest_pts import plugin
from pytest_pts.logic import (
    format_rank_explanation,
    normalize_explain_limit,
    should_stop_on_failure,
)


def test_should_stop_on_failure() -> None:
    assert should_stop_on_failure(True, "fail") is True
    assert should_stop_on_failure(True, "pass") is False
    assert should_stop_on_failure(True, "skip") is False
    assert should_stop_on_failure(False, "fail") is False


def test_normalize_explain_limit() -> None:
    assert normalize_explain_limit(10) == 10
    assert normalize_explain_limit(0) == 0
    assert normalize_explain_limit(-5) == 0


def test_format_rank_explanation_empty() -> None:
    assert format_rank_explanation([]) == "[smart-pts] No ranked entries returned to explain."


def test_format_rank_explanation_sorts_and_limits() -> None:
    entries = [
        {"test_id": "tests/test_b.py::test_low", "rank": 3, "selected": False, "fail_prob": 0.05},
        {"test_id": "tests/test_a.py::test_high", "rank": 1, "selected": True, "fail_prob": 0.87654},
        {"test_id": "tests/test_c.py::test_mid", "rank": 2, "selected": True, "fail_prob": None},
    ]

    output = format_rank_explanation(entries, limit=2, model_used="lightgbm")
    lines = output.splitlines()

    assert lines[0] == "[smart-pts] Ranking explanation (model=lightgbm, showing 2/3):"
    assert lines[1] == "  #1 [RUN ] p=0.8765 tests/test_a.py::test_high"
    assert lines[2] == "  #2 [RUN ] p=n/a tests/test_c.py::test_mid"
    assert len(lines) == 3


def test_format_rank_explanation_limit_zero_and_negative_show_all() -> None:
    entries = [
        {"test_id": "t1", "rank": 1, "selected": True, "fail_prob": 0.9},
        {"test_id": "t2", "rank": 2, "selected": False, "fail_prob": 0.1},
    ]

    out_zero = format_rank_explanation(entries, limit=0, model_used="lr")
    out_neg = format_rank_explanation(entries, limit=-3, model_used="lr")

    assert "showing 2/2" in out_zero
    assert "[SKIP] p=0.1000 t2" in out_zero
    assert out_neg == out_zero


class _FakeConfig:
    def __init__(self, options: dict[str, Any]) -> None:
        self._options = options
        self._smart_pts_outcomes: dict[str, dict[str, Any]] = {}
        self._smart_pts_context: dict[str, Any] = {}
        self.deselected: list[Any] = []
        self.hook = SimpleNamespace(pytest_deselected=lambda items: self.deselected.extend(items))

    def getoption(self, name: str) -> Any:
        return self._options.get(name)


def _make_item(nodeid: str, config: _FakeConfig, session: Any) -> Any:
    return SimpleNamespace(nodeid=nodeid, config=config, session=session)


def test_collection_modifyitems_empty_url_skips_request(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    called = False

    def _fail_client(*args: Any, **kwargs: Any) -> None:
        nonlocal called
        called = True
        raise AssertionError("HTTP client must not be called when --pts-url is empty")

    monkeypatch.setattr(httpx, "Client", _fail_client)
    config = _FakeConfig({"--pts-url": "", "--pts-explain": True, "--pts-top-k": 1.0, "--pts-explain-limit": 10})
    items = [_make_item("tests/test_a.py::test_1", config, SimpleNamespace())]

    plugin.pytest_collection_modifyitems(SimpleNamespace(), config, items)  # type: ignore[arg-type]

    assert called is False
    assert capsys.readouterr().out == ""


def test_collection_modifyitems_explain_output_with_mocked_api(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = {
        "commit_sha": "abc123",
        "model_used": "lightgbm",
        "total_tests": 2,
        "selected_tests": 1,
        "ranked_tests": [
            {"test_id": "tests/test_b.py::test_2", "rank": 1, "selected": True, "fail_prob": 0.91},
            {"test_id": "tests/test_a.py::test_1", "rank": 2, "selected": False, "fail_prob": 0.12},
        ],
    }

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return payload

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, *args: Any, **kwargs: Any) -> _FakeResp:
            return _FakeResp()

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    monkeypatch.setattr(plugin, "_collect_git_context", lambda: {"commit_sha": "abc123"})

    config = _FakeConfig(
        {
            "--pts-url": "http://127.0.0.1:8000",
            "--pts-top-k": 0.5,
            "--pts-explain": True,
            "--pts-explain-limit": 10,
        }
    )
    items = [
        _make_item("tests/test_a.py::test_1", config, SimpleNamespace()),
        _make_item("tests/test_b.py::test_2", config, SimpleNamespace()),
    ]

    plugin.pytest_collection_modifyitems(SimpleNamespace(), config, items)  # type: ignore[arg-type]

    assert [item.nodeid for item in items] == ["tests/test_b.py::test_2"]
    assert [item.nodeid for item in config.deselected] == ["tests/test_a.py::test_1"]
    out = capsys.readouterr().out
    assert "model=lightgbm selected=1/2 (top_k=0.5)" in out
    assert "Ranking explanation (model=lightgbm, showing 2/2):" in out
    assert "#1 [RUN ] p=0.9100 tests/test_b.py::test_2" in out
    assert "#2 [SKIP] p=0.1200 tests/test_a.py::test_1" in out


def test_collection_modifyitems_api_failure_falls_back_gracefully(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class _FailingClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FailingClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, *args: Any, **kwargs: Any) -> None:
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "Client", _FailingClient)
    monkeypatch.setattr(plugin, "_collect_git_context", lambda: {"commit_sha": "abc123"})

    config = _FakeConfig(
        {
            "--pts-url": "http://127.0.0.1:8000",
            "--pts-top-k": 0.5,
            "--pts-explain": True,
            "--pts-explain-limit": 10,
        }
    )
    items = [
        _make_item("tests/test_a.py::test_1", config, SimpleNamespace()),
        _make_item("tests/test_b.py::test_2", config, SimpleNamespace()),
    ]

    plugin.pytest_collection_modifyitems(SimpleNamespace(), config, items)  # type: ignore[arg-type]

    assert [item.nodeid for item in items] == ["tests/test_a.py::test_1", "tests/test_b.py::test_2"]
    assert config.deselected == []
    out = capsys.readouterr().out
    assert "API unreachable" in out
    assert "Ranking explanation" not in out


def _drive_makereport(item: Any, when: str, passed: bool, failed: bool) -> None:
    report = SimpleNamespace(
        when=when,
        passed=passed,
        failed=failed,
        duration=0.012,
        longrepr="AssertionError: boom" if failed else "",
    )
    outcome = SimpleNamespace(get_result=lambda: report)
    gen = plugin.pytest_runtest_makereport(item, SimpleNamespace())
    next(gen)
    try:
        gen.send(outcome)
    except StopIteration:
        pass


def test_makereport_triggers_fail_fast_once(capsys: pytest.CaptureFixture[str]) -> None:
    session = SimpleNamespace(shouldstop=False)
    config = _FakeConfig({"--pts-fail-fast": True})
    item1 = _make_item("tests/test_a.py::test_first_fail", config, session)
    item2 = _make_item("tests/test_a.py::test_second_fail", config, session)

    _drive_makereport(item1, when="call", passed=False, failed=True)
    assert session.shouldstop is True
    assert config._smart_pts_outcomes["tests/test_a.py::test_first_fail"]["status"] == "fail"

    _drive_makereport(item2, when="call", passed=False, failed=True)
    out = capsys.readouterr().out
    assert out.count("Fail-fast triggered") == 1
    assert "tests/test_a.py::test_first_fail" in out


def test_makereport_does_not_stop_when_fail_fast_disabled() -> None:
    session = SimpleNamespace(shouldstop=False)
    config = _FakeConfig({"--pts-fail-fast": False})
    item = _make_item("tests/test_a.py::test_fail", config, session)

    _drive_makereport(item, when="call", passed=False, failed=True)
    assert session.shouldstop is False
