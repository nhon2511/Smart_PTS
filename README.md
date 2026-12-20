# Smart-PTS — Predictive Test Selection & Prioritization cho CI/CD

Hệ thống **tự train model ML** (không dùng API LLM bên thứ ba) dự đoán xác suất fail của từng `pytest` test case dựa trên lịch sử Git, lịch sử chạy CI và quan hệ `co-failure`, giúp ưu tiên chạy test rủi ro cao trước (*fail-fast*) hoặc chỉ chạy Top K% test để tiết kiệm thời gian CI/CD.

## Kiến trúc hệ thống

```mermaid
flowchart LR
    A[GitHub PR / Commit] --> B[pytest_pts Plugin]
    B -->|POST /rank-tests| C[FastAPI Inference Service]
    C --> D[(SQLite / PostgreSQL)]
    C --> E[LightGBM / LambdaRank / LogReg]
    B -->|POST /report-results| C
    D --> F[ml/train.py + SHAP + MLflow]
    F -->|model.pkl / metadata.json| E
    D --> G[Streamlit Dashboard]
```

## Kết quả thực nghiệm (*time-based split*, chống data leakage)

### 1. Dữ liệu CI công nghiệp thật — **ABB Robotics `paintcontrol.csv`** (RETECS / ISSTA'17)
*Quy mô:* **`352` CI cycles**, **`89` test cases**, **`25.594` test runs**, **`4.956` failures** (`41` failing cycles ở tập test).  
*(Lưu ý: bộ dữ liệu này chỉ có lịch sử pass/fail và thời gian chạy, không có `changed_files` / `git diff`.)*

| Model | APFD | Recall@20% | CI Time Saved | Avg TTFF |
| :--- | :---: | :---: | :---: | :---: |
| `random` | `0.5159` | `0.2662` | `72.64%` | `441.4 s` |
| `heuristic` | `0.8522` | `0.8244` | `69.41%` | `102.3 s` |
| **`logistic_regression`** *(selected)* | **`0.8492`** | **`0.8189`** | `65.33%` | `110.6 s` |
| `lightgbm_lambdarank` | `0.8149` | `0.7609` | `68.23%` | `150.4 s` |
| `lightgbm` | `0.8124` | `0.7843` | `68.27%` | `179.7 s` |

> **Nhận xét kỹ thuật:** Khi không có đặc trưng `git diff`, xác suất lỗi chủ yếu phụ thuộc đơn điệu vào lịch sử fail gần đây (`fail_rate_last_10`), nên `LogisticRegression` ít overfit hơn cây sâu (`LightGBM`). Ngược lại, ở benchmark có đầy đủ đặc trưng `git diff` + `co-failure` bên dưới, `LightGBM` vượt trội rõ rệt.

### 2. Dữ liệu giả lập (Synthetic Python benchmark)
*Quy mô:* **`350` commits**, **`48` test cases**, **`16.800` test runs**, **`587` failures** (`34` failing commits ở tập test).

| Model | APFD | Recall@20% | CI Time Saved | Avg TTFF |
| :--- | :---: | :---: | :---: | :---: |
| `random` | `0.5354` | `0.2034` | `79.03%` | `7761.23 ms` |
| `heuristic` | `0.7658` | `0.7176` | `81.50%` | `3637.07 ms` |
| `logistic_regression` | `0.7816` | `0.6955` | `83.51%` | `3107.26 ms` |
| **`lightgbm`** | **`0.8264`** | **`0.7389`** | `85.24%` | `2226.40 ms` |
| `lightgbm_lambdarank` | `0.8141` | `0.6341` | **`87.02%`** | **`2169.48 ms`** |

* **Top 3 đặc trưng (SHAP `mean(|SHAP|)` trên benchmark có diff):** `exact_module_match` (`0.9345`), `lines_added` (`0.5422`), `avg_duration_ms` (`0.5414`).
* **Cơ chế an toàn CI:** Chế độ `--pts-fail-fast`, fallback chạy 100% test khi API lỗi, và job **`nightly-full-tests`** chạy định kỳ 100% test suite mỗi đêm trong GitHub Actions.

## Cấu trúc thư mục

```text
smart-pts/
├── api/                    # FastAPI service, clean business logic (service.py), SQLite schema
├── ml/                     # Thu thập data, feature engineering, train (LogReg/LightGBM/LambdaRank), SHAP, MLflow
├── pytest_pts/             # Custom pytest plugin (--pts-url, --pts-top-k, --pts-fail-fast, --pts-explain, --pts-report)
├── dashboard/              # Streamlit dashboard (metrics, model comparison, SHAP, flaky tests, version history)
├── tests/                  # Unit tests (33 tests)
├── specs/                  # Spec Kit specifications (001 → 005)
├── .github/workflows/      # GitHub Actions (PR smart selection + nightly full suite)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Bắt đầu nhanh (Quickstart)

### Cách 1: Chạy local bằng Python
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[ml,dashboard]"

# Sinh dữ liệu mẫu & train + log MLflow + SHAP
python -m ml.collect --mode synthetic --commits 350
python -m ml.train --top-k 0.2 --mlflow

# Chạy API & Dashboard
uvicorn api.main:app --reload --port 8000
streamlit run dashboard/app.py
```

Mở MLflow UI xem lịch sử thí nghiệm:
```powershell
mlflow ui --backend-store-uri sqlite:///data/mlflow.db
```

### Cách 2: Chạy bằng Docker Compose
```powershell
docker compose up --build
```
* FastAPI Docs: `http://127.0.0.1:8000/docs`
* Streamlit Dashboard: `http://127.0.0.1:8501`

### Chạy `pytest` với plugin Smart-PTS
```powershell
pytest --pts-url=http://127.0.0.1:8000 --pts-top-k=0.3 --pts-report --pts-fail-fast --pts-explain
```

## Kiểm thử
```powershell
pytest -v
```
