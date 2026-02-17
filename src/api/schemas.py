"""APIリクエスト・レスポンススキーマ。

FastAPIのエンドポイントで使用するPydanticスキーマを定義する。
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


# ── チャット ─────────────────────────────────────────────────


class CreateSessionRequest(BaseModel):
    """セッション作成リクエスト。"""

    rag_enabled: bool = True
    collection: str = "default"
    system_prompt: str | None = None


class CreateSessionResponse(BaseModel):
    """セッション作成レスポンス。"""

    session_id: str
    rag_enabled: bool
    collection: str
    created_at: datetime


class SendMessageRequest(BaseModel):
    """メッセージ送信リクエスト。"""

    content: str = Field(..., min_length=1, max_length=10000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    stream: bool = False


class SourceChunkResponse(BaseModel):
    """検索結果のソースチャンク情報。"""

    chunk_id: str
    document_id: str
    content: str
    score: float
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class MessageResponse(BaseModel):
    """メッセージレスポンス。"""

    message_id: str
    role: str
    content: str
    timestamp: datetime
    token_count: int | None = None
    sources: list[SourceChunkResponse] = Field(default_factory=list)


class SessionDetailResponse(BaseModel):
    """セッション詳細レスポンス。"""

    session_id: str
    rag_enabled: bool
    collection: str
    message_count: int
    created_at: datetime
    is_active: bool


class SessionListResponse(BaseModel):
    """セッション一覧レスポンス。"""

    sessions: list[SessionDetailResponse]
    total: int


# ── ドキュメント ─────────────────────────────────────────────


class UploadDocumentResponse(BaseModel):
    """ドキュメントアップロードレスポンス。"""

    document_id: str
    filename: str
    chunk_count: int
    status: str = "ingested"


class DocumentListItem(BaseModel):
    """ドキュメント一覧の1アイテム。"""

    document_id: str
    filename: str
    chunk_count: int
    created_at: datetime


class DocumentListResponse(BaseModel):
    """ドキュメント一覧レスポンス。"""

    documents: list[DocumentListItem]
    total: int


# ── ヘルスチェック ───────────────────────────────────────────


class HealthResponse(BaseModel):
    """ヘルスチェックレスポンス。"""

    status: str = "ok"
    version: str = "1.0.0"
    llm_provider: str
    vector_store: str
    environment: str


# ── エラー ───────────────────────────────────────────────────


class ErrorResponse(BaseModel):
    """エラーレスポンス。"""

    error: str
    code: str
    detail: str | None = None


# ── ML評価 ───────────────────────────────────────────────────


class EvaluationRequest(BaseModel):
    """評価リクエスト。"""

    query: str
    expected_answer: str | None = None
    collection: str = "default"


class EvaluationMetrics(BaseModel):
    """各種評価メトリクス。"""

    retrieval_precision: float | None = None
    retrieval_recall: float | None = None
    answer_relevance: float | None = None
    faithfulness: float | None = None
    rouge_l: float | None = None
    latency_ms: float


class EvaluationResponse(BaseModel):
    """評価結果レスポンス。"""

    query: str
    answer: str
    metrics: EvaluationMetrics
    sources_used: int
