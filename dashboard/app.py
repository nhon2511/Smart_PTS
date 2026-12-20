"""Streamlit dashboard for Smart-PTS monitoring, model comparison, and SHAP insights."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("SMART_PTS_URL", "http://127.0.0.1:8000").rstrip("/")
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "ml" / "artifacts"


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


st.set_page_config(page_title="Smart-PTS Dashboard", layout="wide")
st.title("Smart-PTS — Predictive Test Selection Dashboard")
st.caption(f"Connected API: `{API_URL}`")

try:
    with httpx.Client(timeout=3.0) as client:
        summary = client.get(f"{API_URL}/metrics/summary").json()
        flaky = client.get(f"{API_URL}/tests/flaky?limit=15").json()
        model_history = client.get(f"{API_URL}/models/history?limit=10").json()
except Exception as exc:
    st.error(f"Cannot reach Smart-PTS API at `{API_URL}`: {exc}")
    st.stop()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Commits", summary["total_commits"])
col2.metric("Test Cases", summary["total_test_cases"])
col3.metric("Test Runs", summary["total_test_runs"])
col4.metric("Overall Fail Rate", f"{summary['overall_fail_rate'] * 100:.2f}%")
col5.metric("Loaded Model", summary["model_loaded"])

metadata = _load_json(ARTIFACTS_DIR / "metadata.json")
shap_items = _load_json(ARTIFACTS_DIR / "shap_importance.json") or (
    metadata.get("feature_importance", []) if isinstance(metadata, dict) else []
)

if isinstance(metadata, dict) and metadata.get("metrics"):
    st.divider()
    st.subheader("Current Benchmark Comparison")
    comp_rows = []
    for name, metrics in metadata["metrics"].items():
        recall_key = next((k for k in metrics.keys() if k.startswith("recall_at_")), None)
        comp_rows.append(
            {
                "model": name,
                "apfd": metrics.get("apfd", 0.0),
                "recall": metrics.get(recall_key, 0.0) if recall_key else 0.0,
                "ci_time_saved_pct": metrics.get("ci_time_saved_pct", 0.0),
                "avg_ttff_ms": metrics.get("avg_ttff_ms", 0.0),
            }
        )
    comp_df = pd.DataFrame(comp_rows).set_index("model")
    c_left, c_right = st.columns(2)
    with c_left:
        st.caption("APFD & Recall@Top-K (higher is better)")
        st.bar_chart(comp_df[["apfd", "recall"]])
    with c_right:
        st.caption("Average Time To First Failure in ms (lower is better)")
        st.bar_chart(comp_df[["avg_ttff_ms"]])
    st.dataframe(comp_df.reset_index(), use_container_width=True)

if shap_items:
    st.divider()
    st.subheader("SHAP Feature Importance (mean |SHAP|)")
    shap_df = pd.DataFrame(shap_items).set_index("feature")
    st.bar_chart(shap_df[["mean_abs_shap"]])

st.divider()
st.subheader("Model Version Comparison")
if model_history:
    rows = []
    for entry in model_history:
        best = entry.get("best_model", "unknown")
        best_metrics = entry.get("metrics", {}).get(best, {})
        rows.append(
            {
                "version": entry.get("version", ""),
                "trained_at": entry.get("trained_at", ""),
                "best_model": best,
                "apfd": best_metrics.get("apfd"),
                "ci_time_saved_pct": best_metrics.get("ci_time_saved_pct"),
                "avg_ttff_ms": best_metrics.get("avg_ttff_ms"),
            }
        )
    st.dataframe(rows, use_container_width=True)
else:
    st.info("No model history recorded yet.")

st.divider()
st.subheader("Top Flaky Tests (recent 30 runs)")
if flaky:
    st.dataframe(flaky, use_container_width=True)
else:
    st.info("No flaky tests detected yet.")
