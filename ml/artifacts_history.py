"""Helpers for persisting and loading ML model training history."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def record_model_run(
    history_path: Path,
    metadata: dict[str, Any],
    *,
    trained_at: str | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    """Append a training run metadata entry to a JSON history file and return it."""
    now = datetime.now(timezone.utc)
    stamp = trained_at or now.isoformat()
    ver = version or now.strftime("%Y%m%dT%H%M%SZ")

    entry: dict[str, Any] = {
        "version": ver,
        "trained_at": stamp,
        "best_model": metadata.get("best_model", "unknown"),
        "top_k_frac": float(metadata.get("top_k_frac", 0.2)),
        "split_sizes": dict(metadata.get("split_sizes", {})),
        "metrics": dict(metadata.get("metrics", {})),
    }

    existing = _read_history_array(history_path)
    existing.append(entry)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return entry


def load_model_history(
    history_path: Path,
    fallback_metadata_path: Path | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return recorded model runs newest-first, falling back to legacy metadata.json."""
    if limit <= 0:
        return []

    entries = _read_history_array(history_path)
    if not entries and fallback_metadata_path is not None and fallback_metadata_path.exists():
        try:
            meta = json.loads(fallback_metadata_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                entries = [
                    {
                        "version": "legacy",
                        "trained_at": "",
                        "best_model": meta.get("best_model", "unknown"),
                        "top_k_frac": float(meta.get("top_k_frac", 0.2)),
                        "split_sizes": dict(meta.get("split_sizes", {})),
                        "metrics": dict(meta.get("metrics", {})),
                    }
                ]
        except Exception:
            entries = []

    return list(reversed(entries))[:limit]


def _read_history_array(history_path: Path) -> list[dict[str, Any]]:
    if not history_path.exists():
        return []
    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else []
    except Exception:
        return []
