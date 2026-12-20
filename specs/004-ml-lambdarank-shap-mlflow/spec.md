# Feature Specification: 004 — LightGBM LambdaRank, SHAP & MLflow Tracking

## Summary
Upgrade the `smart-pts` ML training and serving pipeline to:
1. Train and compare a **Learning-to-Rank** model (`LGBMRanker`, `objective="lambdarank"`) grouped by `commit_idx` alongside `random`, `heuristic`, `logistic_regression`, and `lightgbm` (`LGBMClassifier`).
2. Compute **SHAP feature importance** (`mean(|SHAP|)`) for the best tree-based model and persist it in `ml/artifacts/metadata.json` and `ml/artifacts/shap_importance.json`.
3. Track training runs, parameters, and metrics with **MLflow** (optional, local `mlruns/`).
4. Support ranker models (`.predict()` without `.predict_proba()`) in `api/service.py:score_feature_rows` while keeping returned scores strictly bounded in `[0, 1]` and preserving rank order.
5. Evaluate on a larger deterministic benchmark dataset (`350` commits) so model comparisons are statistically meaningful.

## Requirements
- **REQ-1 (Ranker Grouping)**: Group training rows by `commit_idx` in strictly chronological order without data leakage.
- **REQ-2 (Serving Parity)**: `score_feature_rows` MUST support both classifiers (`predict_proba`) and rankers (`predict` + numerically stable sigmoid normalization) without crashing.
- **REQ-3 (Explainability)**: When `shap` is installed and the best model is a LightGBM model, record sorted feature importance scores in metadata.
- **REQ-4 (Experiment Tracking)**: When `--mlflow` is enabled and `mlflow` is installed, log params, metrics, and metadata artifact locally without external servers.
- **REQ-5 (Deterministic Tests)**: Unit tests MUST verify group building, ranker scoring bounds/monotonicity, and end-to-end training on an isolated temporary SQLite database.
