# ── ステージ1: ベースイメージ ──────────────────────────────────
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# ── ステージ2: 依存関係のインストール ─────────────────────────
FROM base AS deps

COPY pyproject.toml ./
RUN pip install --no-cache-dir -e ".[dev]" 2>/dev/null || pip install --no-cache-dir .

# ── ステージ3: アプリケーション ───────────────────────────────
FROM deps AS app

COPY src/ ./src/
COPY ui/ ./ui/
COPY tests/ ./tests/
COPY Makefile ./

EXPOSE 8000 8501

# FastAPIサーバーをデフォルトで起動
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
