"""OpenAI互換APIクライアント。

vLLM、LM Studio、LocalAI、text-generation-webuiなど、
OpenAI互換のREST APIを提供するサーバーと通信する。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from src.core.exceptions import LLMConnectionError, LLMGenerationError
from src.core.logging import get_logger
from src.llm.base import BaseLLMClient, LLMResponse
from src.models.chat import ChatMessage

logger = get_logger(__name__)


class OpenAICompatibleClient(BaseLLMClient):
    """OpenAI互換APIクライアント。

    Args:
        base_url: APIサーバーのベースURL (例: http://localhost:8080/v1)。
        api_key: APIキー (ローカルサーバーではダミー値でも可)。
        model: 使用するモデル名。
        timeout: リクエストタイムアウト(秒)。
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8080/v1",
        api_key: str = "dummy",
        model: str = "local-model",
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(timeout),
        )

    def _build_messages(self, messages: list[ChatMessage]) -> list[dict[str, str]]:
        return [{"role": m.role.value, "content": m.content} for m in messages]

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """OpenAI互換APIで応答を生成する。"""
        payload = {
            "model": self._model,
            "messages": self._build_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        try:
            resp = await self._client.post("/chat/completions", json=payload)
            resp.raise_for_status()
        except httpx.ConnectError as e:
            raise LLMConnectionError("OpenAI Compatible", str(e)) from e
        except httpx.HTTPStatusError as e:
            raise LLMGenerationError(f"HTTP {e.response.status_code}") from e

        data = resp.json()
        choice = data["choices"][0]
        usage = data.get("usage", {})

        return LLMResponse(
            content=choice["message"]["content"],
            model=data.get("model", self._model),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            finish_reason=choice.get("finish_reason", "stop"),
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """OpenAI互換APIでストリーミング応答を生成する。"""
        payload = {
            "model": self._model,
            "messages": self._build_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        try:
            async with self._client.stream(
                "POST", "/chat/completions", json=payload,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        yield content
        except httpx.ConnectError as e:
            raise LLMConnectionError("OpenAI Compatible", str(e)) from e

    async def health_check(self) -> bool:
        """APIサーバーの稼働状態を確認する。"""
        try:
            resp = await self._client.get("/models")
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def get_model_name(self) -> str:
        return self._model

    async def close(self) -> None:
        await self._client.aclose()
