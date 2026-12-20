"""Deterministic unit and endpoint tests for ML model version history."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main as api_main
from ml.artifacts_history import load_model_history, record_model_run


def test_record_and_load_model_history_newest_first(tmp_path: Path) -> None:
    history_path = tmp_path / "model_history.json"
    record_model_run(
        history_path,
        {
            "best_model": "logistic_regression",
            "top_k_frac": 0.2,
            "split_sizes": {"train": 10, "val": 2, "test": 3},
            "metrics": {"logistic_regression": {"apfd": 0.72, "ci_time_saved_pct": 80.0}},
        },
        trained_at="2026-12-20T01:00:00+00:00",
        version="v1",
    )
    record_model_run(
        history_path,
        {
            "best_model": "lightgbm",
            "top_k_frac": 0.2,
            "split_sizes": {"train": 20, "val": 4, "test": 5},
            "metrics": {"lightgbm": {"apfd": 0.85, "ci_time_saved_pct": 88.0}},
        },
        trained_at="2026-12-20T02:00:00+00:00",
        version="v2",
    )

    loaded = load_model_history(history_path, limit=10)
    assert [entry["version"] for entry in loaded] == ["v2", "v1"]
    assert loaded[0]["best_model"] == "lightgbm"
    assert load_model_history(history_path, limit=1) == [loaded[0]]
    assert load_model_history(history_path, limit=0) == []


def test_load_model_history_falls_back_to_legacy_metadata(tmp_path: Path) -> None:
    history_path = tmp_path / "missing_history.json"
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "best_model": "logistic_regression",
                "top_k_frac": 0.2,
                "split_sizes": {"train": 100, "val": 20, "test": 20},
                "metrics": {"logistic_regression": {"apfd": 0.7254}},
            }
        ),
        encoding="utf-8",
    )

    loaded = load_model_history(history_path, fallback_metadata_path=metadata_path)
    assert len(loaded) == 1
    assert loaded[0]["version"] == "legacy"
    assert loaded[0]["best_model"] == "logistic_regression"


def test_load_model_history_empty_when_no_files(tmp_path: Path) -> None:
    assert load_model_history(tmp_path / "none.json", fallback_metadata_path=tmp_path / "meta.json") == []


def test_models_history_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_main, "ARTIFACTS_DIR", tmp_path)
    record_model_run(
        tmp_path / "model_history.json",
        {
            "best_model": "lightgbm",
            "top_k_frac": 0.3,
            "split_sizes": {"train": 30, "val": 10, "test": 10},
            "metrics": {"lightgbm": {"apfd": 0.81, "ci_time_saved_pct": 85.2}},
        },
        trained_at="2026-12-20T03:00:00+00:00",
        version="20261220T030000Z",
    )

    client = TestClient(api_main.app)
    resp = client.get("/models/history?limit=5")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["version"] == "20261220T030000Z"
    assert data[0]["best_model"] == "lightgbm"
    assert data[0]["metrics"]["lightgbm"]["apfd"] == 0.81
