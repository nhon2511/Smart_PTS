# Feature Specification: API Clean Architecture & Comprehensive Test Suite

**Feature Branch**: `002-api-clean-arch-tests`

**Created**: 2026-12-20

**Status**: Draft

**Input**: User description: "Tách business logic (tính ranking, heuristic fallback, flaky score) khỏi api/main.py sang service module riêng, thêm unit test cho api/schemas.py, api/db.py, endpoint /rank-tests, /report-results, metrics & flaky detection, và contract test giữa api/schemas.py và pytest_pts/"

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Decoupled API Business Logic (Priority: P1)

A maintainer wants ranking, heuristic fallback scoring, diff entropy, test module parsing, and flaky detection extracted from `api/main.py` into a pure, typed service module (`api/service.py`) so logic can be reused and unit-tested without FastAPI or SQLite.

**Why this priority**: Directly satisfies Constitution Principle I (Clean Architecture & Module Boundaries) and Principle III (Unit Testing for Business Logic).

**Independent Test**: Import `api.service` directly in unit tests and verify ranking, heuristic probability clamping, module parsing, and flaky scoring with zero database or HTTP setup.

**Acceptance Scenarios**:

1. **Given** feature rows and no ML model (`model=None`), **When** `score_feature_rows` is called, **Then** it computes heuristic probabilities clamped within `[0.01, 0.99]`.
2. **Given** `test_ids`, probabilities, and `top_k_frac`, **When** `build_ranked_items` is called, **Then** items are sorted descending by probability, assigned 1-based ranks, and mark `max(1, round(n * top_k_frac))` top items as `selected=True`.
3. **Given** chronological run histories, **When** `compute_flaky_tests` is called, **Then** only tests with at least 3 runs and at least 1 flip inside the trailing 30-run window are returned, sorted by `(flakiness_score, flips)` descending and truncated to `limit`.

---

### User Story 2 - Endpoint & Persistence Verification (Priority: P2)

A developer wants automated tests covering `api/schemas.py`, `api/db.py`, and all FastAPI endpoints (`/health`, `/rank-tests`, `/report-results`, `/metrics/summary`, `/tests/flaky`) against an isolated temporary SQLite database.

**Why this priority**: Prevents regressions in persistence, validation, and prediction-to-outcome tracking without touching `data/smart_pts.db`.

**Independent Test**: Use `tmp_path` SQLite DB and FastAPI `TestClient` (with `DEFAULT_DB_PATH` patched) to exercise full rank → report → metrics → flaky workflows.

**Acceptance Scenarios**:

1. **Given** an empty temp DB, **When** `/report-results` records commits and runs, **Then** `/metrics/summary` accurately reflects commit, test case, run counts, and overall fail rate.
2. **Given** `/rank-tests` records predictions and `/report-results` reports outcomes for the same commit, **When** both succeed, **Then** `predictions.actual_status` is updated in SQLite.
3. **Given** invalid `top_k_frac` (e.g., `0.0` or `1.5`) or invalid status literal, **When** validated by `api/schemas.py`, **Then** Pydantic raises a validation error.

---

### User Story 3 - API ↔ `pytest_pts` Contract Test (Priority: P3)

A maintainer wants an automated contract test verifying that payloads produced by `api.schemas.RankTestsResponse` are cleanly consumed by `pytest_pts.logic.format_rank_explanation` and `pytest_pts.plugin`.

**Why this priority**: Catches schema drift between server and plugin before CI breaks.

**Independent Test**: Serialize a `RankTestsResponse` via `.model_dump()` and feed it directly into `format_rank_explanation` and the plugin's collection hook.

**Acceptance Scenarios**:

1. **Given** a `RankTestsResponse.model_dump()` payload, **When** passed to `format_rank_explanation`, **Then** every item renders its exact `rank`, `RUN`/`SKIP` state, `fail_prob` formatted to 4 decimals, and `test_id`.

## Requirements *(mandatory)*

- **FR-001**: Extract pure typed helpers (`test_file_and_module`, `compute_diff_entropy`, `compute_heuristic_prob`, `score_feature_rows`, `build_ranked_items`, `compute_overall_fail_rate`, `compute_flaky_tests`) into `api/service.py`.
- **FR-002**: Refactor `api/main.py` to delegate business logic to `api/service.py` while keeping all endpoint routes, HTTP contracts, and database queries backward-compatible.
- **FR-003**: Add unit tests in `tests/test_api_service.py` covering `api/service.py`, `api/schemas.py`, and `api/db.py`.
- **FR-004**: Add endpoint tests in `tests/test_api_endpoints.py` using an isolated temporary SQLite database (`tmp_path`) for `/health`, `/rank-tests`, `/report-results`, `/metrics/summary`, and `/tests/flaky`.
- **FR-005**: Add a contract test verifying `RankTestsResponse` output matches what `pytest_pts.logic` and `pytest_pts.plugin` consume.

## Success Criteria *(mandatory)*

- **SC-001**: Zero business logic duplication between `api/main.py` and `api/service.py`.
- **SC-002**: All existing and new `pytest` tests pass deterministically without touching `data/smart_pts.db` or requiring a running server.
- **SC-003**: Contract test passes verifying `api/schemas.py` ↔ `pytest_pts/` compatibility.
