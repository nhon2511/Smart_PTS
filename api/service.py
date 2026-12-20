"""Pure business logic for Smart-PTS ranking, heuristic fallback, and flaky detection."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from api.schemas import FlakyTestItem, RankedTestItem
from ml.features import FEATURE_COLUMNS


def extract_test_file_and_module(test_id: str) -> tuple[str, str]:
    """Extract normalized test file path and module stem from a pytest nodeid."""
    file_path = test_id.split("::", 1)[0]
    stem = Path(file_path).stem.lower()
    if stem.startswith("test_"):
        stem = stem[len("test_") :]
    if stem.endswith("_test"):
        stem = stem[: -len("_test")]
    return file_path, stem


def compute_diff_entropy(changed_files: list[str]) -> float:
    """Compute log2-scaled diff entropy proxy from the changed file list."""
    return math.log2(len(changed_files) + 1) if changed_files else 0.0


def compute_heuristic_prob(features: dict[str, float]) -> float:
    """Compute fallback failure probability when no trained ML model is loaded."""
    raw = (
        0.45 * features["exact_module_match"]
        + 0.30 * features["co_failure_score"]
        + 0.20 * features["fail_rate_last_10"]
        + 0.05 * features["touched_config_file"]
    )
    return min(0.99, max(0.01, raw))


def _sigmoid_scores(raw_scores: list[float]) -> list[float]:
    """Map raw ranking margins into (0, 1) while preserving monotonic rank order."""
    normalized: list[float] = []
    for val in raw_scores:
        if val >= 0:
            z = math.exp(-min(val, 60.0))
            prob = 1.0 / (1.0 + z)
        else:
            z = math.exp(max(val, -60.0))
            prob = z / (1.0 + z)
        normalized.append(float(prob))
    return normalized


def score_feature_rows(feature_rows: list[dict[str, float]], model: Any = None) -> list[float]:
    """Score feature rows using a loaded classifier/ranker model or the heuristic fallback."""
    if not feature_rows:
        return []
    if model is not None:
        import numpy as np

        matrix = np.array([[row[col] for col in FEATURE_COLUMNS] for row in feature_rows], dtype=float)
        if hasattr(model, "predict_proba"):
            return [float(prob) for prob in model.predict_proba(matrix)[:, 1]]
        raw_preds = [float(val) for val in model.predict(matrix)]
        return _sigmoid_scores(raw_preds)
    return [compute_heuristic_prob(row) for row in feature_rows]


def build_ranked_items(
    test_ids: list[str],
    probs: list[float],
    top_k_frac: float,
) -> list[RankedTestItem]:
    """Sort tests by predicted failure probability descending and apply top-K selection."""
    paired = sorted(zip(test_ids, probs), key=lambda pair: pair[1], reverse=True)
    keep_count = max(1, int(round(len(paired) * top_k_frac))) if paired else 0

    ranked_items: list[RankedTestItem] = []
    for rank_idx, (tid, prob) in enumerate(paired, start=1):
        ranked_items.append(
            RankedTestItem(
                test_id=tid,
                fail_prob=round(prob, 4),
                rank=rank_idx,
                selected=rank_idx <= keep_count,
            )
        )
    return ranked_items


def compute_overall_fail_rate(total_fails: int, total_runs: int) -> float:
    """Compute rounded overall fail rate safely when total_runs is zero."""
    if total_runs <= 0:
        return 0.0
    return round(total_fails / total_runs, 4)


def compute_flaky_tests(
    history: dict[str, list[int]],
    limit: int = 10,
    window: int = 30,
    min_runs: int = 3,
) -> list[FlakyTestItem]:
    """Detect flaky tests using status flip frequency across the trailing window."""
    if limit <= 0:
        return []

    items: list[FlakyTestItem] = []
    for tid, seq in history.items():
        recent = seq[-window:] if window > 0 else seq
        if len(recent) < min_runs:
            continue
        flips = sum(1 for a, b in zip(recent, recent[1:]) if a != b)
        if flips <= 0:
            continue
        score = flips / (len(recent) - 1)
        fail_rate = sum(recent) / len(recent)
        items.append(
            FlakyTestItem(
                test_id=tid,
                runs_considered=len(recent),
                flips=flips,
                flakiness_score=round(score, 4),
                fail_rate_30d=round(fail_rate, 4),
            )
        )

    items.sort(key=lambda item: (item.flakiness_score, item.flips), reverse=True)
    return items[:limit]
