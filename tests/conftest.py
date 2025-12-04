"""共通テストフィクスチャ。"""

from __future__ import annotations

import os
from collections.abc import Generator
from unittest.mock import MagicMock

import pytest

# テスト時はdotenvを読まない
os.environ["APP_ENV"] = "development"
os.environ["APP_DEBUG"] = "true"
os.environ["LOG_LEVEL"] = "DEBUG"


@pytest.fixture
def mock_settings():
    """テスト用の設定オブジェクトを返す。"""
    from src.core.config import AppSettings

    return AppSettings(
        app_env="development",
        app_debug=True,
        log_level="DEBUG",
        llm_provider="ollama",
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.2",
        vector_store_type="chroma",
        rag_chunk_size=256,
        rag_chunk_overlap=32,
        rag_top_k=3,
    )
