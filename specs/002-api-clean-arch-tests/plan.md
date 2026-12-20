# Implementation Plan: API Clean Architecture & Comprehensive Test Suite

**Branch**: `002-api-clean-arch-tests` | **Date**: 2026-12-20 | **Spec**: [spec.md](file:///d:/smart-pts/smart-pts/specs/002-api-clean-arch-tests/spec.md)

## Summary

Extract pure ranking, heuristic scoring, diff entropy, module parsing, fail-rate, and flaky-score calculations from `api/main.py` into `api/service.py`, then add deterministic tests for services, schemas, SQLite DB helpers, FastAPI endpoints, and the `api/schemas.py` ↔ `pytest_pts` contract.

## Technical Context

- **Language**: Python (`.venv`)
- **Frameworks**: FastAPI, Pydantic v2, sqlite3, pytest
- **Files**:
  - New: `api/service.py`
  - Updated: `api/main.py`
  - New: `tests/test_api_service.py`
  - New: `tests/test_api_endpoints.py`

## Constitution Check

- **I. Clean Architecture & Module Boundaries**: PASS — Pure computation moves to `api/service.py`; `api/main.py` owns HTTP routes and SQLite queries only.
- **II. Type-Safe Python & Explicit Contracts**: PASS — Full type annotations and Pydantic models preserved and tested.
- **III. Unit Testing for Business Logic (NON-NEGOTIABLE)**: PASS — Comprehensive deterministic tests using `tmp_path` SQLite DBs.
- **IV. Graceful Fallback & CI Safety**: PASS — Contract tests guard plugin compatibility.
- **V. Reproducible ML & Observable Evaluation**: PASS — Existing `FEATURE_COLUMNS` and `compute_pair_features` unchanged.
