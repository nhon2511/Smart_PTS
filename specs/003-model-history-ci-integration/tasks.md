# Tasks: Model Version History, Comparison & CI Integration

- [x] T001 Create `ml/artifacts_history.py` with `record_model_run` and `load_model_history`
- [x] T002 Record training runs in `ml/train.py`
- [x] T003 Add `ModelVersionEntry` to `api/schemas.py` and `GET /models/history` to `api/main.py`
- [x] T004 Render model version comparison table in `dashboard/app.py`
- [x] T005 Enable `--pts-fail-fast --pts-explain --pts-explain-limit=10` in `.github/workflows/smart-ci.yml`
- [x] T006 Add `tests/test_model_history.py` and verify full `pytest -v` suite
