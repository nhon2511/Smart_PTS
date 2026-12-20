# Implementation Plan: Model Version History, Comparison & CI Integration

**Branch**: `003-model-history-ci-integration` | **Date**: 2026-12-20 | **Spec**: [spec.md](file:///d:/smart-pts/smart-pts/specs/003-model-history-ci-integration/spec.md)

## Files Affected
- `ml/artifacts_history.py` (new pure helper)
- `ml/train.py` (record each run)
- `api/schemas.py` (`ModelVersionEntry`)
- `api/main.py` (`GET /models/history`)
- `dashboard/app.py` (Model Version Comparison table)
- `.github/workflows/smart-ci.yml` (`--pts-fail-fast --pts-explain --pts-explain-limit=10`)
- `tests/test_model_history.py` (deterministic unit & endpoint tests)
