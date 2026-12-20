# Feature Specification: Model Version History, Comparison & CI Integration

**Feature Branch**: `003-model-history-ci-integration`

**Created**: 2026-12-20

**Status**: Draft

## User Scenarios & Testing

### User Story 1 - Persist & Compare ML Model Versions (Priority: P1)
Training runs append structured metrics (`apfd`, `recall_at_20pct`, `ci_time_saved_pct`, `avg_ttff_ms`) with timestamps to `ml/artifacts/model_history.json`, exposed via `GET /models/history` and rendered in the Streamlit dashboard.

### User Story 2 - CI Workflow Integration (Priority: P2)
`.github/workflows/smart-ci.yml` enables `--pts-fail-fast --pts-explain --pts-explain-limit=10` when `SMART_PTS_URL` is configured.

## Requirements
- **FR-001**: Pure typed helper `ml/artifacts_history.py` provides `record_model_run` and `load_model_history` (with legacy fallback to `metadata.json` when `model_history.json` is absent).
- **FR-002**: `ml/train.py` records each training run to `ml/artifacts/model_history.json`.
- **FR-003**: `api/schemas.py` defines `ModelVersionEntry` and `api/main.py` exposes `GET /models/history?limit=20`.
- **FR-004**: `dashboard/app.py` displays the model version comparison table from `/models/history`.
- **FR-005**: `.github/workflows/smart-ci.yml` enables `--pts-fail-fast --pts-explain --pts-explain-limit=10` when `SMART_PTS_URL` is set.
- **FR-006**: Deterministic unit and endpoint tests in `tests/test_model_history.py` verify persistence, fallback, ordering, and API contract.
