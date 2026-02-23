"""チャットリポジトリ。

チャットセッションとメッセージの永続化を管理する。
現在はインメモリ実装。将来的にSQLiteやRedisに置換可能。
"""

from __future__ import annotations

from src.core.exceptions import ChatSessionNotFoundError
from src.core.logging import get_logger
from src.models.chat import ChatSession

logger = get_logger(__name__)


class ChatRepository:
    """チャットセッションリポジトリ(インメモリ)。"""

    def __init__(self) -> None:
        self._sessions: dict[str, ChatSession] = {}

    async def save(self, session: ChatSession) -> None:
        """セッションを保存する。"""
        self._sessions[session.id] = session

    async def get(self, session_id: str) -> ChatSession:
        """セッションを取得する。"""
        if session_id not in self._sessions:
            raise ChatSessionNotFoundError(session_id)
        return self._sessions[session_id]

    async def list_active(self) -> list[ChatSession]:
        """アクティブなセッション一覧を返す。"""
        return [s for s in self._sessions.values() if s.is_active]

    async def delete(self, session_id: str) -> bool:
        """セッションを削除する。"""
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    async def count(self) -> int:
        """セッション数を返す。"""
        return len(self._sessions)
