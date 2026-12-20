# Tasks: 004 — LightGBM LambdaRank, SHAP & MLflow Tracking

- [x] Create `spec.md`, `plan.md`, and `tasks.md`
- [x] Update `api/service.py` to support ranker models (`.predict()` + sigmoid)
- [x] Add `build_group_rows`, `LGBMRanker`, SHAP importance, and optional MLflow logging to `ml/train.py`
- [x] Add unit tests in `tests/test_ml_ranking.py`
- [x] Regenerate 350-commit benchmark DB and run `python -m ml.train --top-k 0.2 --mlflow`
- [x] Run full `pytest` suite and verify all tests pass
