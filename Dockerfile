FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml requirements.txt README.md ./
COPY api ./api
COPY ml ./ml
COPY pytest_pts ./pytest_pts
COPY dashboard ./dashboard

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[ml,dashboard]"

EXPOSE 8000 8501

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
