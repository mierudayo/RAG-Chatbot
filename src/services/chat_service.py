"""チャットサービス。

会話セッション管理やRAGパイプラインの統合を行う上位サービス。
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from src.core.exceptions import ChatSessionNotFoundError
from src.core.logging import get_logger
from src.llm.base import LLMResponse
from src.models.chat import ChatMessage, ChatSession, MessageRole
from src.models.document import SearchResult
from src.rag.pipeline import RAGPipeline
from src.services.llm_service import LLMService

logger = get_logger(__name__)


class ChatService:
    """チャットサービス。

    Args:
        llm_service: LLMサービス。
        rag_pipeline: RAGパイプライン(Noneの場合RAG無効)。
    """

    def __init__(
        self,
        llm_service: LLMService,
        rag_pipeline: RAGPipeline | None = None,
    ) -> None:
        self._llm = llm_service
        self._rag = rag_pipeline
        self._sessions: dict[str, ChatSession] = {}

    def create_session(self, *, rag_enabled: bool = True, collection: str = "default") -> ChatSession:
        """新しいチャットセッションを作成する。"""
        session = ChatSession(rag_enabled=rag_enabled, collection_name=collection)
        self._sessions[session.id] = session
        logger.info("セッション作成", session_id=session.id, rag=rag_enabled)
        return session

    def get_session(self, session_id: str) -> ChatSession:
        """セッションを取得する。"""
        if session_id not in self._sessions:
            raise ChatSessionNotFoundError(session_id)
        return self._sessions[session_id]

    def list_sessions(self) -> list[ChatSession]:
        """アクティブなセッション一覧を返す。"""
        return [s for s in self._sessions.values() if s.is_active]

    async def send_message(
        self,
        session_id: str,
        content: str,
        *,
        temperature: float | None = None,
    ) -> tuple[ChatMessage, list[SearchResult]]:
        """メッセージを送信し応答を得る。

        Args:
            session_id: セッションID。
            content: ユーザーメッセージ。
            temperature: LLMサンプリング温度。

        Returns:
            (アシスタントメッセージ, 使用された検索結果) のタプル。
        """
        session = self.get_session(session_id)
        session.add_message(MessageRole.USER, content)

        sources: list[SearchResult] = []

        if session.rag_enabled and self._rag:
            response, sources = await self._rag.query(
                content,
                session,
                collection=session.collection_name,
                temperature=temperature or 0.7,
            )
        else:
            messages = session.get_recent_messages()
            response = await self._llm.generate(
                messages, temperature=temperature,
            )

        assistant_msg = session.add_message(
            MessageRole.ASSISTANT,
            response.content,
            token_count=response.total_tokens,
            source_chunks=[s.chunk.id for s in sources],
        )

        logger.info(
            "メッセージ応答",
            session_id=session_id,
            tokens=response.total_tokens,
            sources=len(sources),
        )
        return assistant_msg, sources

    async def stream_message(
        self,
        session_id: str,
        content: str,
    ) -> AsyncIterator[str]:
        """メッセージをストリーミングで応答する。"""
        session = self.get_session(session_id)
        session.add_message(MessageRole.USER, content)

        if session.rag_enabled and self._rag:
            async for chunk in self._rag.stream_query(
                content, session, collection=session.collection_name,
            ):
                yield chunk
        else:
            messages = session.get_recent_messages()
            async for chunk in self._llm.stream(messages):
                yield chunk

    def delete_session(self, session_id: str) -> None:
        """セッションを削除する。"""
        session = self.get_session(session_id)
        session.is_active = False
        logger.info("セッション削除", session_id=session_id)
