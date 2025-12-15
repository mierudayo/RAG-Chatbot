"""チャット関連のデータモデル。

会話セッション、メッセージ、ロールを定義する。
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


class MessageRole(str, Enum):
    """メッセージの送信者ロール。"""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """1件のチャットメッセージ。"""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)

    # RAGで使用されたソースチャンク
    source_chunks: list[str] = Field(default_factory=list)
    # 推論に要したトークン数
    token_count: int | None = None


class ChatSession(BaseModel):
    """チャットセッション(会話スレッド)。"""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = ""
    messages: list[ChatMessage] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    is_active: bool = True

    # RAG有効フラグ
    rag_enabled: bool = True
    # 使用するコレクション名
    collection_name: str = "default"

    def add_message(self, role: MessageRole, content: str, **kwargs: object) -> ChatMessage:
        """セッションにメッセージを追加する。

        Args:
            role: メッセージのロール。
            content: メッセージの内容。
            **kwargs: ChatMessageの追加フィールド。

        Returns:
            追加されたChatMessage。
        """
        message = ChatMessage(role=role, content=content, **kwargs)
        self.messages.append(message)
        self.updated_at = datetime.now(timezone.utc)
        return message

    def get_recent_messages(self, limit: int = 20) -> list[ChatMessage]:
        """最新N件のメッセージを取得する。

        Args:
            limit: 取得する最大メッセージ数。

        Returns:
            最新のメッセージリスト。
        """
        return self.messages[-limit:]

    def clear_history(self) -> None:
        """会話履歴をクリアする(システムメッセージは保持)。"""
        self.messages = [m for m in self.messages if m.role == MessageRole.SYSTEM]
        self.updated_at = datetime.now(timezone.utc)

    @property
    def message_count(self) -> int:
        """メッセージ総数を返す。"""
        return len(self.messages)

    @property
    def total_tokens(self) -> int:
        """セッション全体の推定トークン数を返す。"""
        return sum(m.token_count or 0 for m in self.messages)
