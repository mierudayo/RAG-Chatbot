"""src.core.exceptions のテスト。"""

from __future__ import annotations

import pytest

from src.core.exceptions import (
    AppError,
    ChatError,
    ChatSessionNotFoundError,
    CollectionNotFoundError,
    DocumentIngestionError,
    DocumentNotFoundError,
    EmbeddingError,
    LLMConnectionError,
    LLMError,
    LLMGenerationError,
    LLMTokenLimitError,
    RAGError,
    RateLimitExceededError,
    ValidationError,
    VectorStoreError,
)


class TestAppError:
    """AppError基底クラスのテスト。"""

    def test_message_and_code(self):
        err = AppError("テストエラー", code="TEST")
        assert err.message == "テストエラー"
        assert err.code == "TEST"
        assert str(err) == "テストエラー"

    def test_default_code(self):
        err = AppError("テスト")
        assert err.code == "APP_ERROR"


class TestLLMExceptions:
    """LLM関連例外のテスト。"""

    def test_llm_connection_error(self):
        err = LLMConnectionError("Ollama", "接続拒否")
        assert "Ollama" in err.message
        assert "接続拒否" in err.message
        assert err.code == "LLM_ERROR"

    def test_llm_connection_error_without_detail(self):
        err = LLMConnectionError("Ollama")
        assert "Ollama" in err.message

    def test_llm_generation_error(self):
        err = LLMGenerationError("タイムアウト")
        assert "タイムアウト" in err.message

    def test_llm_token_limit_error(self):
        err = LLMTokenLimitError(token_count=5000, max_tokens=4096)
        assert "5000" in err.message
        assert "4096" in err.message

    def test_inheritance(self):
        assert issubclass(LLMConnectionError, LLMError)
        assert issubclass(LLMError, AppError)


class TestRAGExceptions:
    """RAG関連例外のテスト。"""

    def test_document_not_found(self):
        err = DocumentNotFoundError("doc-123")
        assert "doc-123" in err.message
        assert err.code == "RAG_ERROR"

    def test_document_ingestion_error(self):
        err = DocumentIngestionError("サポートされていない形式")
        assert "サポートされていない形式" in err.message

    def test_embedding_error(self):
        err = EmbeddingError("モデルが見つかりません")
        assert "モデルが見つかりません" in err.message


class TestVectorStoreExceptions:
    """ベクトルストア関連例外のテスト。"""

    def test_collection_not_found(self):
        err = CollectionNotFoundError("my-collection")
        assert "my-collection" in err.message
        assert err.code == "VECTOR_STORE_ERROR"


class TestChatExceptions:
    """チャット関連例外のテスト。"""

    def test_session_not_found(self):
        err = ChatSessionNotFoundError("session-456")
        assert "session-456" in err.message
        assert err.code == "CHAT_ERROR"


class TestOtherExceptions:
    """バリデーション・レートリミット例外のテスト。"""

    def test_validation_error(self):
        err = ValidationError("URLが無効です")
        assert err.code == "VALIDATION_ERROR"

    def test_rate_limit_exceeded(self):
        err = RateLimitExceededError()
        assert err.code == "RATE_LIMIT_EXCEEDED"
        assert "上限" in err.message
