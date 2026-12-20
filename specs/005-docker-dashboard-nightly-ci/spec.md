# Feature Specification: 005 — Docker Packaging, Dashboard Charts & Nightly CI

## Summary
Productionize `smart-pts` for easy demo, evaluation, and CV presentation:
1. **Docker & Compose**: Provide `Dockerfile`, `docker-compose.yml`, and `.dockerignore` to start both FastAPI (`api`) and Streamlit (`dashboard`) services with shared volumes for `data/` and `ml/artifacts/`.
2. **Dashboard v2**: Enhance `dashboard/app.py` to display:
   - KPI summary cards (commits, tests, runs, fail rate, loaded model).
   - Model comparison charts (`APFD`, `Recall@20%`, `CI Time Saved %`) from `ml/artifacts/metadata.json` / `/models/history`.
   - **SHAP Feature Importance** bar chart from `ml/artifacts/shap_importance.json` (or `metadata.json`).
   - Top Flaky Tests & Model Version History tables (preserving existing functionality).
3. **Nightly Full-Suite CI**: Add a scheduled `nightly-full-tests` job in `.github/workflows/smart-ci.yml` that runs 100% of the test suite daily to guarantee zero missed regressions when PR builds use `--pts-top-k`.
4. **README Benchmarks**: Update `README.md` with the reproducible 350-commit benchmark table, SHAP insights, MLflow UI command, and Docker quickstart.
