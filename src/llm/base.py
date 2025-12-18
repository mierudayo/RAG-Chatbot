"""LLMクライアント抽象基底クラス。

すべてのLLMプロバイダー実装が準拠するインタフェースを定義する。
"""

from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from src.models.chat import ChatMessage


@dataclass(frozen=True)
class LLMResponse:
    """LLMからの応答。"""

    content: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = "stop"
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        """応答が正常に完了したかどうかを返す。"""
        return self.finish_reason == "stop"


class BaseLLMClient(abc.ABC):
    """LLMクライアントの抽象基底クラス。

    すべてのプロバイダー固有クライアントはこのクラスを継承し、
    generate() と stream() を実装する。
    """

    @abc.abstractmethod
    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """メッセージ列から応答を生成する。

        Args:
            messages: 会話履歴のメッセージリスト。
            temperature: サンプリング温度 (0.0-2.0)。
            max_tokens: 最大生成トークン数。

        Returns:
            LLMResponse オブジェクト。
        """

    @abc.abstractmethod
    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """メッセージ列から応答をストリーミング生成する。

        Args:
            messages: 会話履歴のメッセージリスト。
            temperature: サンプリング温度。
            max_tokens: 最大生成トークン数。

        Yields:
            応答テキストの断片。
        """
        yield ""  # pragma: no cover

    @abc.abstractmethod
    async def health_check(self) -> bool:
        """プロバイダーの接続状態を確認する。

        Returns:
            接続可能な場合True。
        """

    @abc.abstractmethod
    def get_model_name(self) -> str:
        """使用中のモデル名を返す。"""
