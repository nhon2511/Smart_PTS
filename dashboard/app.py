"""Starter Streamlit dashboard for Smart-PTS."""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("SMART_PTS_URL", "http://127.0.0.1:8000").rstrip("/")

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
