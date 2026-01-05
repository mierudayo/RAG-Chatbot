"""LLMクライアントのテスト。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.llm.base import BaseLLMClient, LLMResponse
from src.llm.ollama_client import OllamaClient
from src.llm.huggingface_client import HuggingFaceClient
from src.llm.openai_compatible_client import OpenAICompatibleClient
from src.models.chat import ChatMessage, MessageRole


class TestLLMResponse:
    """LLMResponseのテスト。"""

    def test_create_response(self):
        resp = LLMResponse(content="こんにちは", model="test")
        assert resp.content == "こんにちは"
        assert resp.model == "test"
        assert resp.is_complete is True

    def test_incomplete_response(self):
        resp = LLMResponse(content="途中", finish_reason="length")
        assert resp.is_complete is False

    def test_token_counts(self):
        resp = LLMResponse(
            content="test",
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        )
        assert resp.total_tokens == 30

    def test_frozen(self):
        resp = LLMResponse(content="test")
        with pytest.raises(AttributeError):
            resp.content = "changed"


class TestOllamaClient:
    """OllamaClientのテスト。"""

    def test_init(self):
        client = OllamaClient(base_url="http://localhost:11434", model="llama3.2")
        assert client.get_model_name() == "llama3.2"

    def test_build_messages(self):
        client = OllamaClient()
        messages = [
            ChatMessage(role=MessageRole.SYSTEM, content="システム"),
            ChatMessage(role=MessageRole.USER, content="質問"),
        ]
        result = client._build_messages(messages)
        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[1]["content"] == "質問"

    @pytest.mark.asyncio
    async def test_health_check_failure(self):
        client = OllamaClient(base_url="http://localhost:99999")
        result = await client.health_check()
        assert result is False
        await client.close()


class TestHuggingFaceClient:
    """HuggingFaceClientのテスト。"""

    def test_init(self):
        client = HuggingFaceClient(model_name="test-model", device="cpu")
        assert client.get_model_name() == "test-model"

    def test_build_prompt(self):
        client = HuggingFaceClient()
        messages = [
            ChatMessage(role=MessageRole.SYSTEM, content="S"),
            ChatMessage(role=MessageRole.USER, content="U"),
            ChatMessage(role=MessageRole.ASSISTANT, content="A"),
        ]
        prompt = client._build_prompt(messages)
        assert "System: S" in prompt
        assert "User: U" in prompt
        assert "Assistant: A" in prompt


class TestOpenAICompatibleClient:
    """OpenAICompatibleClientのテスト。"""

    def test_init(self):
        client = OpenAICompatibleClient(
            base_url="http://localhost:8080/v1",
            model="test",
        )
        assert client.get_model_name() == "test"

    def test_build_messages(self):
        client = OpenAICompatibleClient()
        messages = [ChatMessage(role=MessageRole.USER, content="test")]
        result = client._build_messages(messages)
        assert result[0]["role"] == "user"

    @pytest.mark.asyncio
    async def test_health_check_failure(self):
        client = OpenAICompatibleClient(base_url="http://localhost:99999/v1")
        result = await client.health_check()
        assert result is False
        await client.close()
