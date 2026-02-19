"""APIスキーマのテスト。"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from src.api.schemas import (
    CreateSessionRequest,
    CreateSessionResponse,
    ErrorResponse,
    EvaluationMetrics,
    HealthResponse,
    MessageResponse,
    SendMessageRequest,
    SourceChunkResponse,
)


class TestCreateSessionRequest:
    """CreateSessionRequestのテスト。"""

    def test_defaults(self) -> None:
        req = CreateSessionRequest()
        assert req.rag_enabled is True
        assert req.collection == "default"

    def test_custom_values(self) -> None:
        req = CreateSessionRequest(rag_enabled=False, collection="docs")
        assert req.rag_enabled is False
        assert req.collection == "docs"


class TestSendMessageRequest:
    """SendMessageRequestのテスト。"""

    def test_valid_message(self) -> None:
        req = SendMessageRequest(content="こんにちは")
        assert req.content == "こんにちは"
        assert req.temperature is None
        assert req.stream is False

    def test_with_temperature(self) -> None:
        req = SendMessageRequest(content="test", temperature=0.5)
        assert req.temperature == 0.5

    def test_empty_content_rejected(self) -> None:
        with pytest.raises((ValueError, ValidationError)):
            SendMessageRequest(content="")


class TestCreateSessionResponse:
    """CreateSessionResponseのテスト。"""

    def test_serialization(self) -> None:
        now = datetime.now(UTC)
        resp = CreateSessionResponse(
            session_id="abc123",
            rag_enabled=True,
            collection="default",
            created_at=now,
        )
        assert resp.session_id == "abc123"
        data = resp.model_dump()
        assert "session_id" in data


class TestMessageResponse:
    """MessageResponseのテスト。"""

    def test_with_sources(self) -> None:
        src = SourceChunkResponse(
            chunk_id="c1", document_id="d1",
            content="テスト内容", score=0.95,
        )
        msg = MessageResponse(
            message_id="m1", role="assistant",
            content="回答です", timestamp=datetime.now(UTC),
            sources=[src],
        )
        assert len(msg.sources) == 1
        assert msg.sources[0].score == 0.95


class TestHealthResponse:
    """HealthResponseのテスト。"""

    def test_fields(self) -> None:
        resp = HealthResponse(
            llm_provider="ollama",
            vector_store="chroma",
            environment="development",
        )
        assert resp.status == "ok"
        assert resp.version == "1.0.0"


class TestErrorResponse:
    """ErrorResponseのテスト。"""

    def test_with_detail(self) -> None:
        err = ErrorResponse(error="not found", code="NOT_FOUND", detail="id=123")
        assert err.detail == "id=123"


class TestEvaluationMetrics:
    """EvaluationMetricsのテスト。"""

    def test_all_none_except_latency(self) -> None:
        m = EvaluationMetrics(latency_ms=42.5)
        assert m.retrieval_precision is None
        assert m.latency_ms == 42.5
