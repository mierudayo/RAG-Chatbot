.PHONY: install test lint format clean run-api run-ui docker-up docker-down

# 依存関係のインストール
install:
	python -m pip install -e ".[dev]"

# テスト実行
test:
	pytest tests/ -v --tb=short --cov=src --cov-report=term-missing

# ユニットテストのみ
test-unit:
	pytest tests/unit/ -v --tb=short

# 統合テストのみ
test-integration:
	pytest tests/integration/ -v --tb=short

# リンター実行
lint:
	ruff check src/ tests/
	mypy src/

# コードフォーマット
format:
	ruff check --fix src/ tests/
	ruff format src/ tests/

# API サーバー起動
run-api:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# Streamlit UI 起動
run-ui:
	streamlit run src/ui/streamlit_app.py --server.port 8501

# Docker Compose 起動
docker-up:
	docker compose up --build -d

# Docker Compose 停止
docker-down:
	docker compose down -v

# キャッシュ・ビルド成果物の削除
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage dist build *.egg-info
	rm -rf chroma_data faiss_index
