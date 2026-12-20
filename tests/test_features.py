"""Basic unit tests for Smart-PTS feature engineering and evaluation metrics."""

from ml.evaluate import compute_apfd, evaluate_rankings
from ml.features import compute_pair_features


def test_compute_apfd_perfect_and_worst():
    assert compute_apfd([1, 0, 0, 0]) == 0.875
    assert compute_apfd([0, 0, 0, 1]) == 0.125
    assert compute_apfd([0, 0, 0, 0]) is None


def test_exact_module_match_feature():
    feats = compute_pair_features(
        changed_files=["src/payments.py"],
        lines_added=25,
        lines_deleted=5,
        is_config_changed=0,
        diff_entropy=1.0,
        test_id="tests/test_payments.py::test_charge",
        test_file_path="tests/test_payments.py",
        test_history=[0, 1, 0, 1],
        duration_history=[100.0, 120.0],
        commits_since_last_fail=1,
        co_failure_counts={("src/payments.py", "tests/test_payments.py::test_charge"): 2},
        file_touch_counts={"src/payments.py": 4},
    )
    assert feats["exact_module_match"] == 1.0
    assert feats["co_failure_score"] == 0.5
    assert feats["flip_count"] == 3.0


def test_evaluate_rankings_aggregates_metrics():
    rows = [
        {"commit_sha": "c1", "label": 1, "duration_ms": 100.0},
        {"commit_sha": "c1", "label": 0, "duration_ms": 200.0},
        {"commit_sha": "c1", "label": 0, "duration_ms": 200.0},
        {"commit_sha": "c1", "label": 0, "duration_ms": 500.0},
    ]
    scores = [0.95, 0.2, 0.1, 0.05]
    metrics = evaluate_rankings(rows, scores, top_k_frac=0.25)
    assert metrics["apfd"] == 0.875
    assert metrics["recall_at_25pct"] == 1.0
    assert metrics["ci_time_saved_pct"] == 90.0
    assert metrics["avg_ttff_ms"] == 100.0
