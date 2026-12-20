"""Train and compare baselines, Logistic Regression, LightGBM Classifier, and LightGBM LambdaRank.

Uses strict time-based splitting to prevent data leakage, computes SHAP feature
importance for tree models, and optionally logs runs to local MLflow tracking.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from api.db import DEFAULT_DB_PATH, get_connection
from ml.artifacts_history import record_model_run
from ml.evaluate import evaluate_rankings
from ml.features import FEATURE_COLUMNS, build_feature_rows_from_db

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def time_based_split(
    rows: list[dict[str, Any]],
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    commit_ids = sorted({int(r["commit_idx"]) for r in rows})
    n = len(commit_ids)
    train_end = commit_ids[max(0, int(n * train_frac) - 1)]
    val_end = commit_ids[max(0, int(n * (train_frac + val_frac)) - 1)]

    train = [r for r in rows if int(r["commit_idx"]) <= train_end]
    val = [r for r in rows if train_end < int(r["commit_idx"]) <= val_end]
    test = [r for r in rows if int(r["commit_idx"]) > val_end]
    return train, val, test


def build_group_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[int]]:
    """Order rows chronologically by commit_idx and return (ordered_rows, group_sizes)."""
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["commit_idx"])].append(row)

    ordered: list[dict[str, Any]] = []
    group_sizes: list[int] = []
    for commit_idx in sorted(grouped.keys()):
        bucket = grouped[commit_idx]
        ordered.extend(bucket)
        group_sizes.append(len(bucket))
    return ordered, group_sizes


def heuristic_scores(rows: list[dict[str, Any]]) -> list[float]:
    return [
        2.0 * float(r["exact_module_match"])
        + 1.5 * float(r["co_failure_score"])
        + 1.0 * float(r["fail_rate_last_10"])
        + 0.3 * float(r["touched_config_file"])
        for r in rows
    ]


def compute_shap_importance(
    model: Any,
    X_sample: Any,
    feature_columns: list[str],
    max_samples: int = 250,
) -> list[dict[str, float | str]]:
    """Compute sorted mean |SHAP| feature importance for a tree-based model."""
    try:
        import numpy as np
        import shap
    except ImportError:
        return []

    if len(X_sample) == 0:
        return []

    sample = X_sample[:max_samples]
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)
        # Binary classifiers in some SHAP versions return [neg_class, pos_class].
        if isinstance(shap_values, list):
            values = np.asarray(shap_values[-1], dtype=float)
        else:
            values = np.asarray(shap_values, dtype=float)
            if values.ndim == 3:
                values = values[:, :, -1]

        mean_abs = np.mean(np.abs(values), axis=0)
        items = [
            {"feature": col, "mean_abs_shap": round(float(score), 6)}
            for col, score in zip(feature_columns, mean_abs)
        ]
        items.sort(key=lambda item: float(item["mean_abs_shap"]), reverse=True)
        return items
    except Exception:
        return []


def _log_to_mlflow(
    metadata: dict[str, Any],
    results: dict[str, dict[str, float]],
    artifacts_dir: Path,
    top_k_frac: float,
) -> str | None:
    try:
        import mlflow
    except ImportError:
        print("MLflow not installed; skipping experiment tracking.")
        return None

    mlflow_db = PROJECT_ROOT / "data" / "mlflow.db"
    mlflow_db.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db.as_posix()}")
    mlflow.set_experiment("smart-pts")

    with mlflow.start_run(run_name=f"train_{metadata['best_model']}") as run:
        mlflow.log_param("best_model", metadata["best_model"])
        mlflow.log_param("top_k_frac", top_k_frac)
        mlflow.log_param("num_features", len(FEATURE_COLUMNS))
        for split_name, size in metadata["split_sizes"].items():
            mlflow.log_param(f"split_{split_name}", size)

        for model_name, metrics in results.items():
            for metric_name, val in metrics.items():
                mlflow.log_metric(f"{model_name}.{metric_name}", float(val))

        meta_path = artifacts_dir / "metadata.json"
        if meta_path.exists():
            mlflow.log_artifact(str(meta_path))
        shap_path = artifacts_dir / "shap_importance.json"
        if shap_path.exists():
            mlflow.log_artifact(str(shap_path))
        return run.info.run_id


def train_and_evaluate(
    db_path: Path = DEFAULT_DB_PATH,
    top_k_frac: float = 0.2,
    artifacts_dir: Path = ARTIFACTS_DIR,
    use_mlflow: bool = False,
) -> dict[str, dict[str, float]]:
    with get_connection(db_path) as conn:
        rows = build_feature_rows_from_db(conn)

    if not rows:
        raise RuntimeError(f"No data found in {db_path}. Run `python -m ml.collect` first.")

    train_rows, val_rows, test_rows = time_based_split(rows)
    results: dict[str, dict[str, float]] = {}

    rng = random.Random(42)
    results["random"] = evaluate_rankings(
        test_rows, [rng.random() for _ in test_rows], top_k_frac=top_k_frac
    )
    results["heuristic"] = evaluate_rankings(
        test_rows, heuristic_scores(test_rows), top_k_frac=top_k_frac
    )

    try:
        import joblib
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X_train = np.array([[r[c] for c in FEATURE_COLUMNS] for r in train_rows], dtype=float)
        y_train = np.array([r["label"] for r in train_rows], dtype=int)
        X_test = np.array([[r[c] for c in FEATURE_COLUMNS] for r in test_rows], dtype=float)

        logreg = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
            ]
        )
        logreg.fit(X_train, y_train)
        logreg_scores = logreg.predict_proba(X_test)[:, 1].tolist()
        results["logistic_regression"] = evaluate_rankings(test_rows, logreg_scores, top_k_frac=top_k_frac)

        candidates: list[tuple[str, Any, dict[str, float]]] = [
            ("logistic_regression", logreg, results["logistic_regression"])
        ]

        try:
            import lightgbm as lgb

            pos = int(y_train.sum())
            neg = len(y_train) - pos
            scale_pos = (neg / pos) if pos > 0 else 1.0

            clf = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                scale_pos_weight=scale_pos,
                random_state=42,
                verbose=-1,
            )
            clf.fit(X_train, y_train)
            clf_scores = clf.predict_proba(X_test)[:, 1].tolist()
            results["lightgbm"] = evaluate_rankings(test_rows, clf_scores, top_k_frac=top_k_frac)
            candidates.append(("lightgbm", clf, results["lightgbm"]))

            grouped_train, train_groups = build_group_rows(train_rows)
            X_rank_train = np.array([[r[c] for c in FEATURE_COLUMNS] for r in grouped_train], dtype=float)
            y_rank_train = np.array([r["label"] for r in grouped_train], dtype=int)

            if len(train_groups) >= 2 and int(y_rank_train.sum()) > 0:
                ranker = lgb.LGBMRanker(
                    objective="lambdarank",
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=31,
                    random_state=42,
                    verbose=-1,
                )
                ranker.fit(X_rank_train, y_rank_train, group=train_groups)
                ranker_scores = [float(v) for v in ranker.predict(X_test)]
                results["lightgbm_lambdarank"] = evaluate_rankings(
                    test_rows, ranker_scores, top_k_frac=top_k_frac
                )
                candidates.append(("lightgbm_lambdarank", ranker, results["lightgbm_lambdarank"]))
        except ImportError:
            print("LightGBM not installed; skipping LGBMClassifier and LGBMRanker.")

        recall_key = f"recall_at_{int(top_k_frac * 100)}pct"
        best_model_name, best_model_obj, _ = max(
            candidates,
            key=lambda item: (item[2].get("apfd", 0.0), item[2].get(recall_key, 0.0)),
        )

        artifacts_dir.mkdir(parents=True, exist_ok=True)
        shap_importance: list[dict[str, float | str]] = []
        if best_model_name.startswith("lightgbm"):
            shap_importance = compute_shap_importance(best_model_obj, X_test, FEATURE_COLUMNS)
        if not shap_importance:
            # Still compute SHAP from LightGBM classifier/ranker if available for explainability.
            for name, obj, _ in candidates:
                if name.startswith("lightgbm"):
                    shap_importance = compute_shap_importance(obj, X_test, FEATURE_COLUMNS)
                    if shap_importance:
                        break

        if shap_importance:
            (artifacts_dir / "shap_importance.json").write_text(
                json.dumps(shap_importance, indent=2), encoding="utf-8"
            )

        joblib.dump(best_model_obj, artifacts_dir / "model.pkl")
        metadata: dict[str, Any] = {
            "best_model": best_model_name,
            "feature_columns": FEATURE_COLUMNS,
            "top_k_frac": top_k_frac,
            "split_sizes": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
            "metrics": results,
            "feature_importance": shap_importance[:10],
        }
        (artifacts_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        if use_mlflow:
            run_id = _log_to_mlflow(metadata, results, artifacts_dir, top_k_frac)
            if run_id:
                metadata["mlflow_run_id"] = run_id
                (artifacts_dir / "metadata.json").write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8"
                )

        record_model_run(artifacts_dir / "model_history.json", metadata)
    except ImportError:
        print("scikit-learn/joblib not installed; evaluated random & heuristic baselines only.")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Smart-PTS models.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--top-k", type=float, default=0.2)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--mlflow", action="store_true", help="Log run metrics & artifacts to local MLflow.")
    args = parser.parse_args()

    results = train_and_evaluate(
        db_path=args.db,
        top_k_frac=args.top_k,
        artifacts_dir=args.artifacts_dir,
        use_mlflow=args.mlflow,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
