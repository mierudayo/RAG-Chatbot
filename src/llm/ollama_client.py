"""Ollamaクライアント。

ローカルで稼働するOllamaサーバーと通信し、
LLM推論のリクエスト・レスポンスを処理する。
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


class OllamaClient(BaseLLMClient):
    """Ollama REST API クライアント。

    Args:
        base_url: OllamaサーバーのベースURL。
        model: 使用するモデル名 (例: llama3.2, mistral)。
        timeout: リクエストタイムアウト(秒)。
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout),
        )

    def _build_messages(self, messages: list[ChatMessage]) -> list[dict[str, str]]:
        """ChatMessageリストをOllama API形式に変換する。"""
        return [{"role": m.role.value, "content": m.content} for m in messages]

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Ollamaで応答を生成する。"""
        payload = {
            "model": self._model,
            "messages": self._build_messages(messages),
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        try:
            resp = await self._client.post("/api/chat", json=payload)
            resp.raise_for_status()
        except httpx.ConnectError as e:
            raise LLMConnectionError("Ollama", str(e)) from e
        except httpx.HTTPStatusError as e:
            raise LLMGenerationError(f"HTTP {e.response.status_code}") from e

        data = resp.json()
        message_data = data.get("message", {})

        return LLMResponse(
            content=message_data.get("content", ""),
            model=data.get("model", self._model),
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            total_tokens=(
                data.get("prompt_eval_count", 0) + data.get("eval_count", 0)
            ),
            finish_reason="stop" if data.get("done") else "length",
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """Ollamaでストリーミング応答を生成する。"""
        payload = {
            "model": self._model,
            "messages": self._build_messages(messages),
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        try:
            async with self._client.stream("POST", "/api/chat", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield content
                    if chunk.get("done"):
                        break
        except httpx.ConnectError as e:
            raise LLMConnectionError("Ollama", str(e)) from e

    async def health_check(self) -> bool:
        """Ollamaサーバーの稼働状態を確認する。"""
        try:
            resp = await self._client.get("/api/tags")
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def get_model_name(self) -> str:
        """使用中のモデル名を返す。"""
        return self._model

    async def list_models(self) -> list[str]:
        """利用可能なモデル一覧を取得する。"""
        try:
            resp = await self._client.get("/api/tags")
            resp.raise_for_status()
            data = resp.json()
            return [m["name"] for m in data.get("models", [])]
        except httpx.HTTPError:
            return []

    async def close(self) -> None:
        """HTTPクライアントを閉じる。"""
        await self._client.aclose()
