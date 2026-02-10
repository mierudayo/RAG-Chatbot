"""LLMサービス。

設定に基づいてLLMクライアントを生成し、応答を管理する。
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from src.core.config import AppSettings, LLMProvider
from src.core.logging import get_logger
from src.llm.base import BaseLLMClient, LLMResponse
from src.llm.huggingface_client import HuggingFaceClient
from src.llm.ollama_client import OllamaClient
from src.llm.openai_compatible_client import OpenAICompatibleClient
from src.models.chat import ChatMessage

logger = get_logger(__name__)


class LLMService:
    """LLMサービス — プロバイダー管理と応答生成。

    Args:
        settings: アプリケーション設定。
    """

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._client: BaseLLMClient | None = None

    def _create_client(self) -> BaseLLMClient:
        """設定に基づいてLLMクライアントを生成する。"""
        provider = self._settings.llm_provider

        if provider == LLMProvider.OLLAMA:
            return OllamaClient(
                base_url=self._settings.ollama_base_url,
                model=self._settings.ollama_model,
            )
        elif provider == LLMProvider.HUGGINGFACE:
            return HuggingFaceClient(
                model_name=self._settings.hf_model_name,
                device=self._settings.hf_device,
                token=self._settings.hf_token,
            )
        elif provider == LLMProvider.OPENAI_COMPATIBLE:
            return OpenAICompatibleClient(
                base_url=self._settings.openai_compatible_base_url,
                api_key=self._settings.openai_compatible_api_key,
                model=self._settings.openai_compatible_model,
            )
        else:
            msg = f"未対応のLLMプロバイダー: {provider}"
            raise ValueError(msg)

    @property
    def client(self) -> BaseLLMClient:
        """LLMクライアントを返す(遅延初期化)。"""
        if self._client is None:
            self._client = self._create_client()
        return self._client

    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """メッセージから応答を生成する。"""
        temp = temperature if temperature is not None else self._settings.chat_temperature
        tokens = max_tokens if max_tokens is not None else self._settings.chat_max_tokens

        logger.info("LLM応答生成開始", provider=self._settings.llm_provider.value)
        response = await self.client.generate(messages, temperature=temp, max_tokens=tokens)
        logger.info("LLM応答生成完了", tokens=response.total_tokens)
        return response

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """メッセージからストリーミング応答を生成する。"""
        temp = temperature if temperature is not None else self._settings.chat_temperature
        tokens = max_tokens if max_tokens is not None else self._settings.chat_max_tokens

        async for chunk in self.client.stream(messages, temperature=temp, max_tokens=tokens):
            yield chunk

    async def health_check(self) -> dict[str, object]:
        """LLMプロバイダーのヘルスチェック。"""
        is_healthy = await self.client.health_check()
        return {
            "provider": self._settings.llm_provider.value,
            "model": self.client.get_model_name(),
            "healthy": is_healthy,
        }

    async def close(self) -> None:
        """リソースを解放する。"""
        if self._client is not None:
            await self._client.close()
            self._client = None
