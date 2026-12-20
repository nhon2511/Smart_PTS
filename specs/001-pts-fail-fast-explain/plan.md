# Implementation Plan: Fail-Fast Mode & Ranking Explanation for `pytest_pts`

**Branch**: `001-pts-fail-fast-explain` | **Date**: 2026-12-20 | **Spec**: [spec.md](file:///d:/smart-pts/smart-pts/specs/001-pts-fail-fast-explain/spec.md)

**Input**: Feature specification from `specs/001-pts-fail-fast-explain/spec.md`

## Summary

Add `--pts-fail-fast`, `--pts-explain`, and `--pts-explain-limit` options to the `pytest_pts` plugin while extracting pure decision and formatting helpers into `pytest_pts/logic.py` for clean separation and deterministic unit testing.

## Technical Context

**Language/Version**: Python (repo `.venv`, compatible with Python 3.10+)
**Primary Dependencies**: `pytest`, `httpx` (already declared)
**Storage**: N/A (client-side plugin only)
**Testing**: `pytest` unit tests under `tests/test_pytest_pts_plugin.py`
**Target Platform**: Cross-platform CLI / CI environments (Windows, Linux, macOS)
**Project Type**: pytest plugin package inside monorepo (`pytest_pts/`)
**Performance Goals**: Zero extra network calls; formatting is O(N) on ranked entries
**Constraints**: Backward-compatible with existing `--pts-url`, `--pts-top-k`, `--pts-report` and `api/schemas.py` (`RankedTestItem`: `test_id`, `fail_prob`, `rank`, `selected`)
**Scale/Scope**: 1 new pure module (`pytest_pts/logic.py`), 1 updated adapter (`pytest_pts/plugin.py`), 1 new test file (`tests/test_pytest_pts_plugin.py`)

## Constitution Check

*GATE: Must pass before implementation.*

- **I. Clean Architecture & Module Boundaries**: PASS — Pure formatting/decision logic extracted to `pytest_pts/logic.py`; pytest hooks remain thin adapters in `pytest_pts/plugin.py`.
- **II. Type-Safe Python & Explicit Contracts**: PASS — All functions in `pytest_pts/logic.py` and modified hooks in `pytest_pts/plugin.py` use explicit type annotations; matches `RankedTestItem` fields (`test_id`, `fail_prob`, `rank`, `selected`).
- **III. Unit Testing for Business Logic (NON-NEGOTIABLE)**: PASS — Deterministic unit tests added in `tests/test_pytest_pts_plugin.py` with no live API/network dependency.
- **IV. Graceful Fallback & CI Safety**: PASS — Network/API errors preserve full test suite in default order with a warning; fail-fast uses `session.shouldstop = True` so `pytest_sessionfinish` still reports outcomes.
- **V. Reproducible ML & Observable Evaluation**: PASS (N/A to ML training; improves observability of ranking output).

## Project Structure

### Source Code (affected files)

```text
pytest_pts/
├── logic.py      # New: pure fail-fast decision, rank partitioning, and explain formatter
└── plugin.py     # Updated: CLI options, delegates logic to pytest_pts.logic

tests/
└── test_pytest_pts_plugin.py   # New: deterministic unit tests for logic & hook behavior
```

## Design Details

### `pytest_pts/logic.py`
1. `should_stop_on_failure(fail_fast_enabled: bool, status: str) -> bool`:
   - Returns `True` iff `fail_fast_enabled` is `True` and `status == "fail"`.
2. `partition_ranked_tests(test_ids: list[str], ranked_entries: list[dict[str, Any]], top_k_frac: float) -> tuple[list[str], list[str]]`:
   - Deterministic helper that computes ordered selected/deselected test IDs (Wait: keep `plugin.py` sorting `pytest.Item` directly using `rank_map`, and keep `logic.py` minimal per YAGNI: `format_rank_explanation` + `should_stop_on_failure` + `normalize_explain_limit`!).
3. `normalize_explain_limit(limit: int) -> int`:
   - Clamps negative values to `0` (`0` means show all entries).
4. `format_rank_explanation(ranked_entries: list[dict[str, Any]], limit: int = 10, model_used: str = "unknown") -> str`:
   - Sorts entries by `rank` ascending (missing ranks sort last).
   - Formats header `[smart-pts] Ranking explanation (model=..., showing X/Y):` and one line per entry:
     `  #<rank> [RUN |SKIP] p=<0.1234 | n/a> <test_id>`
   - Returns `"[smart-pts] No ranked entries returned to explain."` when `ranked_entries` is empty.

### `pytest_pts/plugin.py`
- Add CLI options in `pytest_addoption`:
  - `--pts-fail-fast` (`action="store_true"`, `default=False`)
  - `--pts-explain` (`action="store_true"`, `default=False`)
  - `--pts-explain-limit` (`action="store"`, `type=int`, `default=10`)
- In `pytest_collection_modifyitems`:
  - After successful `/rank-tests` response and printing summary, if `config.getoption("--pts-explain")`, print `format_rank_explanation(...)`.
  - Keep existing `try/except` fallback intact so `--pts-explain` prints nothing misleading on API failure.
- In `pytest_runtest_makereport`:
  - After classifying `status`, call `should_stop_on_failure(bool(item.config.getoption("--pts-fail-fast")), status)`.
  - If `True` and not already stopping (`not item.session.shouldstop`), set `item.session.shouldstop = True` and print `\n[smart-pts] Fail-fast triggered by {item.nodeid}.`.
