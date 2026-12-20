"""Evaluation metrics for Test Case Prioritization (TCP) and Selection (TCS)."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable


def compute_apfd(ordered_labels: list[int]) -> float | None:
    """Average Percentage of Faults Detected for a single commit.

    Returns None if the commit has no failing tests.
    """
    n = len(ordered_labels)
    fault_positions = [i + 1 for i, label in enumerate(ordered_labels) if label == 1]
    m = len(fault_positions)
    if n == 0 or m == 0:
        return None
    return 1.0 - (sum(fault_positions) / (n * m)) + (1.0 / (2.0 * n))


def evaluate_rankings(
    rows: Iterable[dict],
    scores: list[float],
    top_k_frac: float = 0.2,
) -> dict[str, float]:
    """Aggregate APFD, Recall@Top-K%, Time Saved (%), and TTFF across commits."""
    by_commit: dict[str, list[tuple[float, int, float]]] = defaultdict(list)
    for row, score in zip(rows, scores):
        by_commit[row["commit_sha"]].append(
            (float(score), int(row["label"]), float(row.get("duration_ms", 0.0)))
        )

    apfds: list[float] = []
    recalls: list[float] = []
    time_saved_ratios: list[float] = []
    ttff_values: list[float] = []

    for items in by_commit.values():
        items.sort(key=lambda x: x[0], reverse=True)
        labels = [x[1] for x in items]
        durations = [x[2] for x in items]
        total_faults = sum(labels)
        total_duration = sum(durations) or 1.0

        k = max(1, int(round(len(items) * top_k_frac)))
        selected_labels = labels[:k]
        selected_duration = sum(durations[:k])
        time_saved_ratios.append(1.0 - (selected_duration / total_duration))

        if total_faults > 0:
            apfd = compute_apfd(labels)
            if apfd is not None:
                apfds.append(apfd)
            recalls.append(sum(selected_labels) / total_faults)

            elapsed = 0.0
            for label, dur in zip(labels, durations):
                elapsed += dur
                if label == 1:
                    ttff_values.append(elapsed)
                    break

    return {
        "apfd": round(sum(apfds) / len(apfds), 4) if apfds else 0.0,
        f"recall_at_{int(top_k_frac * 100)}pct": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "ci_time_saved_pct": round((sum(time_saved_ratios) / len(time_saved_ratios)) * 100, 2)
        if time_saved_ratios
        else 0.0,
        "avg_ttff_ms": round(sum(ttff_values) / len(ttff_values), 2) if ttff_values else 0.0,
        "failing_commits": float(len(apfds)),
    }
