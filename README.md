# Smart-PTS — Predictive Test Selection & Prioritization cho CI/CD

Hệ thống **tự train model ML** dự đoán xác suất fail của từng `pytest` test case dựa trên lịch sử Git, lịch sử chạy CI và quan hệ `co-failure`, giúp ưu tiên chạy test rủi ro cao trước (*fail-fast*) hoặc chỉ chạy Top K% test để tiết kiệm thời gian CI/CD.

## Kiến trúc hệ thống

```mermaid
flowchart LR
    A[GitHub PR / Commit] --> B[pytest_pts Plugin]
    B -->|POST /rank-tests| C[FastAPI Inference Service]
    C --> D[(SQLite / PostgreSQL)]
    C --> E[LightGBM / LogisticRegression]
    B -->|POST /report-results| C
    D --> F[ml/train.py]
    F -->|model.pkl / metadata.json| E
    D --> G[Streamlit Dashboard]
```

## Cấu trúc thư mục

```text
smart-pts/
├── api/                    # FastAPI inference API + SQLite schema
├── ml/                     # Thu thập data, feature engineering, train, evaluate
├── pytest_pts/             # Custom pytest plugin (--pts-url, --pts-top-k, --pts-report)
├── dashboard/              # Streamlit dashboard (metrics + flaky tests)
├── tests/                  # Unit tests cho feature & metric
├── .github/workflows/      # GitHub Actions workflow mẫu
├── pyproject.toml
└── requirements.txt
```

## Bắt đầu nhanh (Quickstart)

### 1. Tạo môi trường ảo & cài đặt
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[ml,dashboard]"
```

### 2. Sinh dữ liệu mẫu & chạy pipeline ML (Tuần 1–3)
```powershell
python -m ml.collect --mode synthetic --commits 120
python -m ml.train --top-k 0.2
```
*(Khi sẵn sàng với repo thật, dùng `python -m ml.collect --mode git --repo <duong-dan-repo>`.)*

### 3. Chạy FastAPI server
```powershell
uvicorn api.main:app --reload --port 8000
```
Xem tài liệu API tại `http://127.0.0.1:8000/docs`.

### 4. Chạy `pytest` với plugin Smart-PTS
```powershell
pytest --pts-url=http://127.0.0.1:8000 --pts-top-k=0.3 --pts-report
```
Nếu API không phản hồi, plugin sẽ tự **fallback** chạy toàn bộ test theo thứ tự mặc định để không làm sập CI.

### 5. Mở Dashboard
```powershell
streamlit run dashboard/app.py
```

## Kiểm thử
```powershell
pytest
```
