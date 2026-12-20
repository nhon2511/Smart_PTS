# Tasks: API Clean Architecture & Comprehensive Test Suite

## Phase 1: Pure Service Extraction

- [x] T001 Create `api/service.py` with typed pure helpers extracted from `api/main.py` (`extract_test_file_and_module`, `compute_diff_entropy`, `compute_heuristic_prob`, `score_feature_rows`, `build_ranked_items`, `compute_overall_fail_rate`, `compute_flaky_tests`)
- [x] T002 Refactor `api/main.py` to delegate business logic to `api/service.py` without changing API contracts

## Phase 2: Unit, DB, Endpoint & Contract Tests

- [x] T003 [P] Create `tests/test_api_service.py` testing `api/service.py`, `api/schemas.py`, and `api/db.py` (including rollback on error)
- [x] T004 [P] Create `tests/test_api_endpoints.py` testing `/health`, `/rank-tests`, `/report-results`, `/metrics/summary`, `/tests/flaky` with temp SQLite DB plus `RankTestsResponse` ↔ `pytest_pts` contract test

## Phase 3: Verification

- [x] T005 Run full `pytest -v` test suite and confirm zero regressions
