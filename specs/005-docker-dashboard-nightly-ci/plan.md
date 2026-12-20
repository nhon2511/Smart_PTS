# Implementation Plan: 005 — Docker Packaging, Dashboard Charts & Nightly CI

1. Add `.dockerignore`, `Dockerfile`, and `docker-compose.yml` (`api` on port `8000`, `dashboard` on port `8501`).
2. Add `schedule` (`cron: "0 2 * * *"`) and `workflow_dispatch` + `nightly-full-tests` job to `.github/workflows/smart-ci.yml`.
3. Enhance `dashboard/app.py` with read-only visualizations for model comparison metrics and SHAP feature importance, keeping full backward compatibility when artifact files are missing.
4. Update `README.md` with the 350-commit benchmark results, SHAP summary, MLflow UI command, and Docker Compose instructions.
5. Verify syntax (`compileall`), run full `pytest` suite, and mark all tasks complete.
