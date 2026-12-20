# Smart-PTS Constitution

## Core Principles

### I. Clean Architecture & Module Boundaries
Code MUST maintain clear separation across the repository's core domains:
- `api/` owns HTTP transport, request/response schemas, and persistence access.
- `ml/` owns data collection, feature engineering, model training, and evaluation.
- `pytest_pts/` owns pytest hook integration and client calls to the ranking API.
- `dashboard/` owns read-only visualization of stored metrics and flaky test data.

Business logic (feature computation, ranking rules, metric calculation, fallback decisions) MUST NOT be coupled directly to HTTP frameworks, CLI argument parsing, or UI rendering code. Dependencies MUST flow inward toward pure, reusable modules so core logic can be imported and tested independently.

### II. Type-Safe Python & Explicit Contracts
All new and modified Python modules MUST include type annotations for function parameters, return values, and public data structures. API boundaries MUST use explicit Pydantic models in `api/schemas.py` for request validation and response serialization. Configuration and persisted metadata (such as `model.pkl` companions like `metadata.json`) MUST use explicit, documented schemas rather than untyped dictionaries passed across layers.

### III. Unit Testing for Business Logic (NON-NEGOTIABLE)
Every change to core business logic—including feature engineering, evaluation metrics, ranking/selection algorithms, and schema validation—MUST be accompanied by automated `pytest` unit tests under `tests/`. Bug fixes MUST add a regression test demonstrating the fixed behavior. Core logic tests MUST run deterministically without requiring a live API server, external network access, or a pre-populated production database.

### IV. Graceful Fallback & CI Safety
The `pytest_pts` plugin MUST never break a user's CI pipeline when the Smart-PTS API is unreachable, times out, or returns an invalid payload. On any inference failure, the plugin MUST fall back to running the full test suite in default order and emit a clear warning. Selection limits (`--pts-top-k`) and API calls MUST fail open rather than silently dropping tests.

### V. Reproducible ML & Observable Evaluation
Model training and evaluation pipelines in `ml/` MUST produce reproducible artifacts and structured evaluation metrics (such as precision/recall/APFD or top-K failure capture rate) alongside each trained model. Feature definitions used at inference time in `api/` MUST match those used during training in `ml/` to prevent training-serving skew. Synthetic and real-git data collection modes MUST remain cleanly separated and runnable via explicit CLI commands.

## Technology Stack & Constraints

- **Language & Runtime**: Python (aligned with `pyproject.toml` and `.venv`).
- **API & Validation**: FastAPI with Pydantic schemas (`api/`).
- **Persistence**: SQLite for local/default development with a schema designed to remain compatible with PostgreSQL (`data/smart_pts.db`).
- **ML & Data**: scikit-learn / LightGBM pipelines (`ml/`), storing model artifacts under `ml/artifacts/`.
- **Test Integration**: Custom `pytest` plugin (`pytest_pts/`) distributed via `pyproject.toml` entry points.
- **Dashboard**: Streamlit (`dashboard/`).
- **Dependency Hygiene**: New runtime dependencies MUST be justified and declared in `pyproject.toml` (and kept consistent with `requirements.txt` where applicable). Optional heavy dependencies (`ml`, `dashboard`) SHOULD stay in their respective extras groups.

## Development Workflow & Quality Gates

- **Spec-Driven Changes**: Non-trivial features SHOULD follow the Spec Kit flow (`speckit-specify` → `speckit-clarify` → `speckit-plan` → `speckit-tasks` → `speckit-analyze` → `speckit-implement`).
- **Pre-Merge Gates**:
  - `pytest` unit tests MUST pass for all affected business logic.
  - Changes to `api/schemas.py` or ranking contracts MUST be verified against `pytest_pts/` callers.
  - Changes to `ml/features.py` MUST verify parity between training and inference feature extraction.
- **Simplicity First (YAGNI)**: Favor minimal, cohesive modules over speculative abstractions. Extract shared helpers only when duplication or boundary coupling creates a concrete maintenance cost.

## Governance

This constitution supersedes ad-hoc conventions and informal practices across the `smart-pts` repository. All specifications, plans, task lists, and pull requests MUST verify compliance with these principles; any intentional exception MUST be documented with its rationale and scope.

**Amendment Procedure**:
1. Propose changes via `speckit-constitution` (or a dedicated PR updating `.specify/memory/constitution.md`).
2. Record the semantic version bump, modified/added/removed sections, and any follow-up TODOs in the Sync Impact Report.
3. Update dependent specs or plans if a principle change introduces incompatible requirements.

**Versioning Policy**:
- **MAJOR**: Backward-incompatible removals or redefinitions of existing principles.
- **MINOR**: New principles or sections added, or materially expanded governance rules.
- **PATCH**: Clarifications, wording improvements, or typo fixes that do not alter rules.

**Version**: 1.0.0 | **Ratified**: 2026-12-20 | **Last Amended**: 2026-12-20
