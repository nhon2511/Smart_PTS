"""Pure decision and formatting helpers for the Smart-PTS pytest plugin."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def should_stop_on_failure(fail_fast_enabled: bool, status: str) -> bool:
    """Return True when fail-fast mode should halt the session on this outcome."""
    return fail_fast_enabled and status == "fail"


def normalize_explain_limit(limit: int) -> int:
    """Clamp negative explain limits to 0 (where 0 means show all entries)."""
    return limit if limit > 0 else 0


def format_rank_explanation(
    ranked_entries: Sequence[dict[str, Any]],
    limit: int = 10,
    model_used: str = "unknown",
) -> str:
    """Format ranked test entries into a concise, deterministic console summary."""
    if not ranked_entries:
        return "[smart-pts] No ranked entries returned to explain."

    ordered = sorted(ranked_entries, key=lambda entry: entry.get("rank", 10**9))
    effective_limit = normalize_explain_limit(limit)
    shown = ordered[:effective_limit] if effective_limit > 0 else ordered

    lines = [
        f"[smart-pts] Ranking explanation (model={model_used}, showing {len(shown)}/{len(ordered)}):"
    ]
    for entry in shown:
        rank = entry.get("rank", "?")
        selected = bool(entry.get("selected", True))
        state = "RUN " if selected else "SKIP"
        fail_prob = entry.get("fail_prob")
        if isinstance(fail_prob, (int, float)):
            prob_str = f"{fail_prob:.4f}"
        else:
            prob_str = "n/a"
        test_id = str(entry.get("test_id", "<unknown>"))
        lines.append(f"  #{rank} [{state}] p={prob_str} {test_id}")

    return "\n".join(lines)
