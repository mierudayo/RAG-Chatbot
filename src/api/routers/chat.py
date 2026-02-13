"""チャットAPIルーター。

セッション管理とメッセージ送受信のエンドポイントを提供する。
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from starlette.responses import StreamingResponse

from src.api.dependencies import ServiceContainer, get_container
from src.api.schemas import (
    CreateSessionRequest,
    CreateSessionResponse,
    ErrorResponse,
    MessageResponse,
    SendMessageRequest,
    SessionDetailResponse,
    SessionListResponse,
    SourceChunkResponse,
)
from src.core.exceptions import ChatSessionNotFoundError

router = APIRouter(prefix="/chat", tags=["チャット"])


@router.post(
    "/sessions",
    response_model=CreateSessionResponse,
    status_code=201,
    responses={500: {"model": ErrorResponse}},
)
async def create_session(
    body: CreateSessionRequest,
    container: ServiceContainer = Depends(get_container),
) -> CreateSessionResponse:
    """新しいチャットセッションを作成する。"""
    session = container.chat_service.create_session(
        rag_enabled=body.rag_enabled,
        collection=body.collection,
    )
    return CreateSessionResponse(
        session_id=session.id,
        rag_enabled=session.rag_enabled,
        collection=session.collection_name,
        created_at=session.created_at,
    )


@router.get(
    "/sessions",
    response_model=SessionListResponse,
)
async def list_sessions(
    container: ServiceContainer = Depends(get_container),
) -> SessionListResponse:
    """アクティブなセッション一覧を取得する。"""
    sessions = container.chat_service.list_sessions()
    items = [
        SessionDetailResponse(
            session_id=s.id,
            rag_enabled=s.rag_enabled,
            collection=s.collection_name,
            message_count=len(s.messages),
            created_at=s.created_at,
            is_active=s.is_active,
        )
        for s in sessions
    ]
    return SessionListResponse(sessions=items, total=len(items))


@router.get(
    "/sessions/{session_id}",
    response_model=SessionDetailResponse,
    responses={404: {"model": ErrorResponse}},
)
async def get_session(
    session_id: str,
    container: ServiceContainer = Depends(get_container),
) -> SessionDetailResponse:
    """セッション詳細を取得する。"""
    try:
        s = container.chat_service.get_session(session_id)
    except ChatSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=exc.message) from exc
    return SessionDetailResponse(
        session_id=s.id,
        rag_enabled=s.rag_enabled,
        collection=s.collection_name,
        message_count=len(s.messages),
        created_at=s.created_at,
        is_active=s.is_active,
    )


@router.post(
    "/sessions/{session_id}/messages",
    response_model=MessageResponse,
    responses={404: {"model": ErrorResponse}},
)
async def send_message(
    session_id: str,
    body: SendMessageRequest,
    container: ServiceContainer = Depends(get_container),
) -> MessageResponse | StreamingResponse:
    """メッセージを送信し、応答を返す。"""
    try:
        if body.stream:
            return StreamingResponse(
                container.chat_service.stream_message(session_id, body.content),
                media_type="text/event-stream",
            )
        msg, sources = await container.chat_service.send_message(
            session_id, body.content, temperature=body.temperature,
        )
    except ChatSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=exc.message) from exc

    source_items = [
        SourceChunkResponse(
            chunk_id=s.chunk.id,
            document_id=s.chunk.document_id,
            content=s.chunk.content,
            score=s.score,
            metadata=s.chunk.metadata,
        )
        for s in sources
    ]
    return MessageResponse(
        message_id=msg.id,
        role=msg.role.value,
        content=msg.content,
        timestamp=msg.timestamp,
        token_count=msg.token_count,
        sources=source_items,
    )


@router.delete(
    "/sessions/{session_id}",
    status_code=204,
    responses={404: {"model": ErrorResponse}},
)
async def delete_session(
    session_id: str,
    container: ServiceContainer = Depends(get_container),
) -> None:
    """セッションを削除する。"""
    try:
        container.chat_service.delete_session(session_id)
    except ChatSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=exc.message) from exc
