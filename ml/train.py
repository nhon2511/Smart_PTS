"""Train and compare baselines vs LightGBM using strict time-based splitting."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from api.db import DEFAULT_DB_PATH, get_connection
from ml.artifacts_history import record_model_run
from ml.evaluate import evaluate_rankings
from ml.features import FEATURE_COLUMNS, build_feature_rows_from_db

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def time_based_split(rows: list[dict], train_frac: float = 0.7, val_frac: float = 0.15):
    commit_ids = sorted({r["commit_idx"] for r in rows})
    n = len(commit_ids)
    train_end = commit_ids[max(0, int(n * train_frac) - 1)]
    val_end = commit_ids[max(0, int(n * (train_frac + val_frac)) - 1)]

    train = [r for r in rows if r["commit_idx"] <= train_end]
    val = [r for r in rows if train_end < r["commit_idx"] <= val_end]
    test = [r for r in rows if r["commit_idx"] > val_end]
    return train, val, test


def heuristic_scores(rows: list[dict]) -> list[float]:
    return [
        2.0 * r["exact_module_match"]
        + 1.5 * r["co_failure_score"]
        + 1.0 * r["fail_rate_last_10"]
        + 0.3 * r["touched_config_file"]
        for r in rows
    ]


def train_and_evaluate(db_path: Path = DEFAULT_DB_PATH, top_k_frac: float = 0.2) -> dict:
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
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline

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

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        best_model_name = "logistic_regression"
        best_apfd = results["logistic_regression"]["apfd"]
        best_model_obj = logreg

        try:
            import lightgbm as lgb

            pos = int(y_train.sum())
            neg = len(y_train) - pos
            scale_pos = (neg / pos) if pos > 0 else 1.0

            model = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                scale_pos_weight=scale_pos,
                random_state=42,
                verbose=-1,
            )
            model.fit(X_train, y_train)
            lgb_scores = model.predict_proba(X_test)[:, 1].tolist()
            results["lightgbm"] = evaluate_rankings(test_rows, lgb_scores, top_k_frac=top_k_frac)
            if results["lightgbm"]["apfd"] >= best_apfd:
                best_model_name = "lightgbm"
                best_apfd = results["lightgbm"]["apfd"]
                best_model_obj = model
        except ImportError:
            print("LightGBM not installed; skipping LGBMClassifier (using LogisticRegression).")

        joblib.dump(best_model_obj, ARTIFACTS_DIR / "model.pkl")
        metadata = {
            "best_model": best_model_name,
            "feature_columns": FEATURE_COLUMNS,
            "top_k_frac": top_k_frac,
            "split_sizes": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
            "metrics": results,
        }
        (ARTIFACTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        record_model_run(ARTIFACTS_DIR / "model_history.json", metadata)
    except ImportError:
        print("scikit-learn/joblib not installed; evaluated random & heuristic baselines only.")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Smart-PTS models.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--top-k", type=float, default=0.2)
    args = parser.parse_args()

    results = train_and_evaluate(db_path=args.db, top_k_frac=args.top_k)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
