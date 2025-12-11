"""ドキュメント関連のデータモデル。

RAGパイプラインで使用するドキュメント、チャンク、メタデータを定義する。
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, computed_field


class DocumentType(str, Enum):
    """ドキュメントの種別。"""

    TEXT = "text"
    MARKDOWN = "markdown"
    PDF = "pdf"
    HTML = "html"
    CSV = "csv"


class DocumentMetadata(BaseModel):
    """ドキュメントのメタデータ。"""

    source: str = ""
    author: str = ""
    title: str = ""
    language: str = "ja"
    doc_type: DocumentType = DocumentType.TEXT
    tags: list[str] = Field(default_factory=list)
    extra: dict[str, str | int | float | bool] = Field(default_factory=dict)


class Document(BaseModel):
    """RAGパイプラインに投入するドキュメント。"""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @computed_field
    @property
    def content_hash(self) -> str:
        """コンテンツのSHA-256ハッシュ(重複検出に使用)。"""
        return hashlib.sha256(self.content.encode()).hexdigest()[:16]

    @property
    def char_count(self) -> int:
        """文字数を返す。"""
        return len(self.content)

    @property
    def word_count(self) -> int:
        """単語数(空白区切り)を返す。"""
        return len(self.content.split())


class DocumentChunk(BaseModel):
    """ドキュメントを分割したチャンク。

    ベクトルストアに格納される最小単位。
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    content: str
    chunk_index: int
    start_char: int = 0
    end_char: int = 0
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    embedding: list[float] | None = None

    @computed_field
    @property
    def content_hash(self) -> str:
        """チャンクコンテンツのSHA-256ハッシュ。"""
        return hashlib.sha256(self.content.encode()).hexdigest()[:16]

    @property
    def char_count(self) -> int:
        """チャンクの文字数を返す。"""
        return len(self.content)


class SearchResult(BaseModel):
    """ベクトル検索の結果1件。"""

    chunk: DocumentChunk
    score: float = 0.0
    rank: int = 0

    @property
    def is_relevant(self) -> bool:
        """スコアが閾値以上かどうかを返す。"""
        return self.score >= 0.5
