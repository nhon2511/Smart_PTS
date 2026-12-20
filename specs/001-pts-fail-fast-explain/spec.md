# Feature Specification: Fail-Fast Mode & Ranking Explanation for `pytest_pts`

**Feature Branch**: `001-pts-fail-fast-explain`

**Created**: 2026-12-20

**Status**: Draft

**Input**: User description: "Hỗ trợ chế độ fail-fast & giải thích thứ hạng (--pts-explain) cho pytest_pts plugin"

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Fail-Fast Execution on Prioritized Tests (Priority: P1)

A developer or CI pipeline runs `pytest` with Smart-PTS test prioritization enabled and wants the session to stop immediately after the first failing test call so feedback arrives as quickly as possible.

**Why this priority**: Prioritizing high-risk tests delivers maximum CI time savings when paired with immediate stop-on-first-failure.

**Independent Test**: Run `pytest` (or invoke the plugin hook directly) with `--pts-fail-fast` enabled against a test set where the first prioritized test fails and subsequent tests exist; verify the session sets `shouldstop` after the first failure and stops executing remaining tests.

**Acceptance Scenarios**:

1. **Given** `--pts-url` is configured and `--pts-fail-fast` is enabled, **When** a test fails during its call phase, **Then** the plugin marks the session to stop (`shouldstop = True`) and emits a single concise `[smart-pts]` fail-fast message.
2. **Given** `--pts-fail-fast` is NOT enabled, **When** a test fails, **Then** the plugin does not stop the session and all remaining selected tests run normally.
3. **Given** `--pts-fail-fast` and `--pts-report` are both enabled, **When** the session stops early due to a failure, **Then** outcomes collected up to the stop point are still reported to `/report-results`.
4. **Given** `--pts-fail-fast` is enabled and all tests pass, **When** the session completes, **Then** `shouldstop` is never triggered and exit status indicates success.

---

### User Story 2 - Ranking Explanation Output (`--pts-explain`) (Priority: P2)

A developer wants to inspect why tests were prioritized or deselected by viewing the ranked test order, selection decision, and predicted failure probability right in the pytest console output.

**Why this priority**: Transparency builds trust in predictive test selection and makes debugging `--pts-top-k` cutoffs straightforward.

**Independent Test**: Pass a sample `/rank-tests` response payload to the explanation formatter and verify the output displays `rank`, `selected`/`skipped` status, `fail_prob` (when present), and `test_id`, respecting the display limit.

**Acceptance Scenarios**:

1. **Given** `--pts-url` and `--pts-explain` are enabled and `/rank-tests` returns ranked tests, **When** collection modification completes, **Then** the plugin prints a readable ranked summary showing rank, selection state, failure probability, and test ID for the top `N` tests (default 10).
2. **Given** `--pts-explain-limit=0` is passed with `--pts-explain`, **When** collection modification completes, **Then** all ranked tests returned by the API are displayed.
3. **Given** `--pts-explain` is enabled and the API is unreachable or times out, **When** collection modification runs, **Then** the plugin falls back gracefully to the full test suite in default order with a warning and does not print a misleading explanation table.

---

### User Story 3 - Safe Fallback & Disabled State (Priority: P3)

A developer runs `pytest` locally without `--pts-url` or when the Smart-PTS API is unavailable and expects zero crashes and predictable behavior.

**Why this priority**: Preserves Constitution Principle IV (Graceful Fallback & CI Safety).

**Independent Test**: Run plugin hooks with empty `--pts-url` and with a simulated network error; verify no exception propagates and no tests are silently deselected.

**Acceptance Scenarios**:

1. **Given** `--pts-url` is empty, **When** `--pts-explain` is passed, **Then** the plugin performs no network request and prints no ranking table.
2. **Given** `--pts-url` is set and the HTTP request raises an exception, **When** collection runs, **Then** all collected tests remain selected in their original order and a warning is printed.

---

### Edge Cases

- What happens when `ranked_tests` in the API response is empty? No crash; `--pts-explain` skips printing empty rows and logs a brief notice.
- What happens when a ranked entry omits `fail_prob` or `reason` fields? The formatter displays `n/a` (or omits absent optional fields) without raising `KeyError`.
- What happens when `--pts-explain-limit` is negative? Treat it as `0` (or clamp to non-negative) safely without slicing bugs.
- What happens when a test fails during setup/teardown instead of call phase? Only `report.when == "call"` outcomes are tracked for recording, matching existing plugin behavior; fail-fast triggers on call-phase failures recorded by the plugin.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Plugin MUST register `--pts-fail-fast` (boolean flag, default `False`) in the `smart-pts` pytest option group.
- **FR-002**: Plugin MUST register `--pts-explain` (boolean flag, default `False`) and `--pts-explain-limit` (integer, default `10`) in the `smart-pts` pytest option group.
- **FR-003**: Pure decision and formatting logic (whether to stop on failure, ranking explanation formatting, and rank/selection ordering) MUST live in a dedicated, framework-independent module (`pytest_pts/logic.py`) with full type annotations.
- **FR-004**: When `--pts-fail-fast` is enabled, the plugin MUST set `item.session.shouldstop = True` on the first recorded call-phase test failure and emit a single concise message identifying the failing test.
- **FR-005**: When `--pts-url` and `--pts-explain` are both enabled and `/rank-tests` succeeds, the plugin MUST print a formatted explanation table respecting `--pts-explain-limit` (`0` means all entries).
- **FR-006**: On API failure or timeout, the plugin MUST preserve graceful fallback: keep all tests selected in default order, emit a warning, and never crash collection.
- **FR-007**: Deterministic unit tests under `tests/test_pytest_pts_plugin.py` MUST cover fail-fast triggering, explanation formatting (including edge cases), limit handling, and fallback behavior without requiring a live API server.

### Key Entities

- **RankedTestEntry**: API response item representing a prioritized test (`test_id`, `rank`, `selected`, optional `fail_prob` / `prob_fail`, optional `reason`).
- **ExplainOptions**: Display configuration for ranking output (`enabled`, `limit`).

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: With `--pts-fail-fast` enabled, execution stops immediately after the first call-phase failure (`session.shouldstop` becomes `True`).
- **SC-002**: With `--pts-explain` enabled, console output includes `rank`, selection status (`RUN`/`SKIP`), probability, and `test_id` for up to `--pts-explain-limit` entries.
- **SC-003**: 100% of new business logic in `pytest_pts/logic.py` and key plugin hooks are covered by passing deterministic `pytest` unit tests.
- **SC-004**: Existing `pytest_pts` options (`--pts-url`, `--pts-top-k`, `--pts-report`) remain backward-compatible with zero breaking changes.

## Assumptions

- The `/rank-tests` API response format remains backward-compatible; existing `api/schemas.py` does not need breaking changes.
- Fail-fast relies on pytest's native `session.shouldstop` mechanism rather than forcefully terminating the process, ensuring `pytest_sessionfinish` still executes for `--pts-report`.
