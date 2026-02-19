"""src.core.config のテスト。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.core.config import AppSettings, Environment, LLMProvider, VectorStoreType, get_settings


class TestAppSettings:
    """AppSettings のテスト。"""

    def test_default_values(self, mock_settings):
        """デフォルト値が正しく設定されること。"""
        assert mock_settings.app_env == Environment.DEVELOPMENT
        assert mock_settings.app_debug is True
        assert mock_settings.llm_provider == LLMProvider.OLLAMA

    def test_log_level_validation_valid(self):
        """有効なログレベルが受け入れられること。"""
        for level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            settings = AppSettings(log_level=level)
            assert settings.log_level == level

    def test_log_level_validation_case_insensitive(self):
        """ログレベルの大文字小文字が正規化されること。"""
        settings = AppSettings(log_level="debug")
        assert settings.log_level == "DEBUG"

    def test_log_level_validation_invalid(self):
        """無効なログレベルでバリデーションエラーが発生すること。"""
        with pytest.raises((ValueError, ValidationError)):
            AppSettings(log_level="INVALID")

    def test_is_development_property(self, mock_settings):
        """is_developmentプロパティが正しく動作すること。"""
        assert mock_settings.is_development is True

    def test_production_environment(self):
        """本番環境の設定が正しく動作すること。"""
        settings = AppSettings(app_env="production", app_debug=False)
        assert settings.app_env == Environment.PRODUCTION
        assert settings.is_development is False

    def test_rag_chunk_size_bounds(self):
        """RAGチャンクサイズの範囲制約が機能すること。"""
        settings = AppSettings(rag_chunk_size=64)
        assert settings.rag_chunk_size == 64

        with pytest.raises((ValueError, ValidationError)):
            AppSettings(rag_chunk_size=32)

    def test_chat_temperature_bounds(self):
        """チャット温度の範囲制約が機能すること。"""
        settings = AppSettings(chat_temperature=0.0)
        assert settings.chat_temperature == 0.0

        settings = AppSettings(chat_temperature=2.0)
        assert settings.chat_temperature == 2.0

    def test_vector_store_types(self):
        """ベクトルストアの種別が正しく列挙されること。"""
        assert VectorStoreType.CHROMA.value == "chroma"
        assert VectorStoreType.FAISS.value == "faiss"

    def test_llm_providers(self):
        """LLMプロバイダーの種別が正しく列挙されること。"""
        assert LLMProvider.OLLAMA.value == "ollama"
        assert LLMProvider.HUGGINGFACE.value == "huggingface"
        assert LLMProvider.OPENAI_COMPATIBLE.value == "openai_compatible"

    def test_get_settings_returns_instance(self):
        """get_settings()がAppSettingsインスタンスを返すこと。"""
        settings = get_settings()
        assert isinstance(settings, AppSettings)
