"""Unit tests for LambdaRank grouping, ranker serving parity, and ML training pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from api.service import _sigmoid_scores, score_feature_rows
from ml.collect import generate_synthetic_dataset
from ml.features import FEATURE_COLUMNS
from ml.train import build_group_rows, train_and_evaluate


class _DummyRanker:
    """Mock ranker exposing only .predict() (no .predict_proba())."""

    def predict(self, X):  # noqa: N803
        # Rank higher when exact_module_match (index 10) is larger.
        return [float(row[10]) * 3.0 - 1.0 for row in X]


def test_build_group_rows_orders_chronologically():
    rows = [
        {"commit_idx": 5, "test_id": "t1", "label": 0},
        {"commit_idx": 2, "test_id": "t2", "label": 1},
        {"commit_idx": 5, "test_id": "t3", "label": 1},
        {"commit_idx": 2, "test_id": "t4", "label": 0},
        {"commit_idx": 9, "test_id": "t5", "label": 0},
    ]
    ordered, groups = build_group_rows(rows)
    assert [r["commit_idx"] for r in ordered] == [2, 2, 5, 5, 9]
    assert groups == [2, 2, 1]


def test_sigmoid_scores_are_bounded_and_monotonic():
    raw = [-100.0, -2.0, 0.0, 2.0, 100.0]
    probs = _sigmoid_scores(raw)
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert probs == sorted(probs)
    assert abs(probs[2] - 0.5) < 1e-6


def test_score_feature_rows_supports_ranker_without_predict_proba():
    low = {col: 0.0 for col in FEATURE_COLUMNS}
    high = {col: 0.0 for col in FEATURE_COLUMNS}
    high["exact_module_match"] = 1.0

    probs = score_feature_rows([low, high], model=_DummyRanker())
    assert len(probs) == 2
    assert 0.0 < probs[0] < probs[1] < 1.0


def test_train_and_evaluate_runs_lambdarank_and_writes_metadata(tmp_path: Path):
    db_path = tmp_path / "test_pts.db"
    artifacts_dir = tmp_path / "artifacts"
    generate_synthetic_dataset(db_path=db_path, num_commits=40, tests_per_module=4, seed=7)

    results = train_and_evaluate(
        db_path=db_path,
        top_k_frac=0.25,
        artifacts_dir=artifacts_dir,
        use_mlflow=False,
    )

    assert "random" in results
    assert "heuristic" in results
    assert "logistic_regression" in results
    assert "lightgbm" in results
    assert "lightgbm_lambdarank" in results

    meta_path = artifacts_dir / "metadata.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["best_model"] in {"logistic_regression", "lightgbm", "lightgbm_lambdarank"}
    assert "feature_importance" in meta
