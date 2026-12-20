# Implementation Plan: 004 — LightGBM LambdaRank, SHAP & MLflow Tracking

## Changes
1. `api/service.py`:
   - Add `_sigmoid_scores(raw_scores)` helper (numerically stable).
   - Update `score_feature_rows` to call `predict_proba` when available, otherwise `predict` + sigmoid.
2. `ml/train.py`:
   - Add typed helpers:
     - `build_group_rows(rows) -> tuple[list[dict], list[int]]` (ordered by `commit_idx`)
     - `compute_shap_importance(model, X, feature_columns) -> list[dict[str, float]]`
     - `log_to_mlflow(metadata, results, tracking_uri)`
   - Train `LGBMRanker(objective="lambdarank")` in addition to `LGBMClassifier`.
   - Select best model across `logistic_regression`, `lightgbm_classifier`, `lightgbm_lambdarank` using `apfd` (tie-break by `recall_at_Kpct`).
   - Persist `feature_importance` and optional `mlflow_run_id` into `metadata.json`.
3. `tests/test_ml_ranking.py`:
   - Test `build_group_rows`, `_sigmoid_scores`, ranker-only `score_feature_rows`, and `train_and_evaluate` with a temporary DB.
4. Verification:
   - Regenerate `data/smart_pts.db` with `350` synthetic commits.
   - Run `python -m ml.train --top-k 0.2 --mlflow`.
   - Run full `pytest` suite.
