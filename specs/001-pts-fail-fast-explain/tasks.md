# Tasks: Fail-Fast Mode & Ranking Explanation for `pytest_pts`

**Input**: Design documents from `specs/001-pts-fail-fast-explain/`
**Prerequisites**: `plan.md`, `spec.md`

## Phase 1: Foundational Pure Logic (Blocks US1 & US2)

- [x] T001 Create pure typed module `pytest_pts/logic.py` with `should_stop_on_failure`, `normalize_explain_limit`, and `format_rank_explanation`

**Checkpoint**: Core business logic exists independently of pytest hooks and HTTP clients.

## Phase 2: User Story 1 - Fail-Fast Execution (Priority: P1)

- [x] T002 [US1] Register `--pts-fail-fast` option in `pytest_pts/plugin.py` (`pytest_addoption`)
- [x] T003 [US1] Trigger `item.session.shouldstop = True` once with concise `[smart-pts]` message in `pytest_pts/plugin.py` (`pytest_runtest_makereport`) using `should_stop_on_failure`

## Phase 3: User Story 2 - Ranking Explanation Output (Priority: P2)

- [x] T004 [US2] Register `--pts-explain` and `--pts-explain-limit` options in `pytest_pts/plugin.py` (`pytest_addoption`)
- [x] T005 [US2] Print formatted ranking explanation in `pytest_pts/plugin.py` (`pytest_collection_modifyitems`) when `--pts-explain` is enabled and API call succeeds

## Phase 4: Unit Tests & Verification (US1, US2, US3)

- [x] T006 [P] Create deterministic unit tests in `tests/test_pytest_pts_plugin.py` covering `should_stop_on_failure`, `normalize_explain_limit`, `format_rank_explanation` (default limit, limit=0, negative limit, missing `fail_prob`, empty list)
- [x] T007 [P] Add hook-level unit tests in `tests/test_pytest_pts_plugin.py` verifying fail-fast triggers `session.shouldstop`, `--pts-explain` output on mocked API response, and graceful fallback on API failure or empty `--pts-url`
- [x] T008 Run `pytest` using `.venv\Scripts\python.exe -m pytest` to verify all unit tests pass with zero regressions

## Dependencies & Execution Order

- `T001` → `T002`, `T003`, `T004`, `T005`
- `T001`–`T005` → `T006`, `T007` → `T008`
