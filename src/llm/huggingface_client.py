"""HuggingFace Transformersクライアント。

ローカルでHuggingFaceモデルをロードし、推論を実行する。
GPUが利用可能な場合は自動的にGPUを使用する。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from functools import lru_cache

from src.core.exceptions import LLMConnectionError, LLMGenerationError
from src.core.logging import get_logger
from src.llm.base import BaseLLMClient, LLMResponse
from src.models.chat import ChatMessage

logger = get_logger(__name__)


class HuggingFaceClient(BaseLLMClient):
    """HuggingFace Transformers を用いたローカル推論クライアント。

    Args:
        model_name: HuggingFace Hubのモデル名またはローカルパス。
        device: 推論デバイス (cpu, cuda, mps)。
        token: HuggingFace Hub アクセストークン。
    """

    def __init__(
        self,
        model_name: str = "microsoft/DialoGPT-medium",
        device: str = "cpu",
        token: str = "",
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._token = token or None
        self._model = None
        self._tokenizer = None
        self._is_loaded = False

    def _load_model(self) -> None:
        """モデルとトークナイザーを遅延ロードする。"""
        if self._is_loaded:
            return

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            logger.info("モデルをロード中", model=self._model_name, device=self._device)

            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_name,
                token=self._token,
                trust_remote_code=False,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_name,
                token=self._token,
                trust_remote_code=False,
            )

            if self._device != "cpu":
                self._model = self._model.to(self._device)

            self._is_loaded = True
            logger.info("モデルのロード完了", model=self._model_name)

        except Exception as e:
            raise LLMConnectionError("HuggingFace", str(e)) from e

    def _build_prompt(self, messages: list[ChatMessage]) -> str:
        """ChatMessageリストをプロンプト文字列に変換する。"""
        parts: list[str] = []
        for msg in messages:
            if msg.role.value == "system":
                parts.append(f"System: {msg.content}")
            elif msg.role.value == "user":
                parts.append(f"User: {msg.content}")
            elif msg.role.value == "assistant":
                parts.append(f"Assistant: {msg.content}")
        parts.append("Assistant:")
        return "\n".join(parts)

    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """HuggingFaceモデルで応答を生成する。"""
        self._load_model()

        prompt = self._build_prompt(messages)

        try:
            import torch

            inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True)
            if self._device != "cpu":
                inputs = {k: v.to(self._device) for k, v in inputs.items()}

            prompt_tokens = inputs["input_ids"].shape[1]

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature if temperature > 0 else 1.0,
                    do_sample=temperature > 0,
                    pad_token_id=self._tokenizer.eos_token_id,
                )

            generated_ids = outputs[0][prompt_tokens:]
            content = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
            completion_tokens = len(generated_ids)

            return LLMResponse(
                content=content.strip(),
                model=self._model_name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                finish_reason="stop",
            )

        except Exception as e:
            raise LLMGenerationError(str(e)) from e

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """HuggingFaceモデルでストリーミング生成する(擬似ストリーム)。

        ローカルモデルのため、生成後にチャンク分割して返す。
        """
        response = await self.generate(
            messages, temperature=temperature, max_tokens=max_tokens,
        )
        chunk_size = 4
        words = response.content.split()
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            yield chunk + " "
            await asyncio.sleep(0.05)

    async def health_check(self) -> bool:
        """モデルのロード状態を確認する。"""
        try:
            self._load_model()
            return self._is_loaded
        except Exception:
            return False

    def get_model_name(self) -> str:
        return self._model_name

    async def close(self) -> None:
        """リソースを解放する。"""
        self._model = None
        self._tokenizer = None
        self._is_loaded = False
