"""ユーザーデータモデル。

チャットセッションの所有者やアクセス制御に使用する。
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field


class User(BaseModel):
    """アプリケーションユーザー。"""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    username: str
    display_name: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    is_active: bool = True
    preferences: UserPreferences = Field(default_factory=lambda: UserPreferences())


class UserPreferences(BaseModel):
    """ユーザーごとの設定。"""

    llm_provider: str = "ollama"
    llm_model: str = "llama3.2"
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=64, le=32768)
    rag_enabled: bool = True
    theme: str = "light"
    language: str = "ja"
