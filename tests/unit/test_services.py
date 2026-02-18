"""サービス層のテスト。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.config import AppSettings
from src.core.exceptions import ChatSessionNotFoundError
from src.llm.base import LLMResponse
from src.models.chat import ChatMessage, MessageRole
from src.services.chat_service import ChatService
from src.services.embedding_service import EmbeddingService
from src.services.llm_service import LLMService


class TestLLMService:
    """LLMServiceのテスト。"""

    def test_create_ollama_client(self):
        settings = AppSettings(llm_provider="ollama")
        service = LLMService(settings)
        client = service.client
        assert client.get_model_name() == "llama3.2"

    def test_create_openai_compatible_client(self):
        settings = AppSettings(llm_provider="openai_compatible")
        service = LLMService(settings)
        client = service.client
        assert client.get_model_name() == "local-model"

    @pytest.mark.asyncio
    async def test_health_check(self):
        settings = AppSettings(llm_provider="ollama", ollama_base_url="http://localhost:99999")
        service = LLMService(settings)
        result = await service.health_check()
        assert result["provider"] == "ollama"
        assert result["healthy"] is False
        await service.close()


class TestEmbeddingService:
    """EmbeddingServiceのテスト。"""

    @pytest.mark.asyncio
    async def test_dummy_embedding(self):
        service = EmbeddingService()
        emb = await service.embed_text("テスト")
        assert len(emb) == 384
        assert isinstance(emb[0], float)

    @pytest.mark.asyncio
    async def test_dummy_batch(self):
        service = EmbeddingService()
        embeddings = await service.embed_batch(["テスト1", "テスト2"])
        assert len(embeddings) == 2

    @pytest.mark.asyncio
    async def test_deterministic_dummy(self):
        service = EmbeddingService()
        e1 = await service.embed_text("同じテキスト")
        e2 = await service.embed_text("同じテキスト")
        assert e1 == e2

    def test_dimension(self):
        service = EmbeddingService()
        assert service.dimension == 384


class TestChatService:
    """ChatServiceのテスト。"""

    @pytest.fixture
    def chat_service(self):
        settings = AppSettings(llm_provider="ollama")
        llm = LLMService(settings)
        return ChatService(llm_service=llm)

    def test_create_session(self, chat_service):
        session = chat_service.create_session()
        assert session.is_active is True
        assert session.rag_enabled is True

    def test_get_session(self, chat_service):
        session = chat_service.create_session()
        retrieved = chat_service.get_session(session.id)
        assert retrieved.id == session.id

    def test_get_nonexistent_session(self, chat_service):
        with pytest.raises(ChatSessionNotFoundError):
            chat_service.get_session("nonexistent")

    def test_list_sessions(self, chat_service):
        chat_service.create_session()
        chat_service.create_session()
        sessions = chat_service.list_sessions()
        assert len(sessions) == 2

    def test_delete_session(self, chat_service):
        session = chat_service.create_session()
        chat_service.delete_session(session.id)
        sessions = chat_service.list_sessions()
        assert len(sessions) == 0
