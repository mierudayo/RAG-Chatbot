"""リポジトリ層のテスト。"""

from __future__ import annotations

import pytest

from src.core.exceptions import ChatSessionNotFoundError, DocumentNotFoundError
from src.models.chat import ChatSession
from src.models.document import Document
from src.repositories.chat_repository import ChatRepository
from src.repositories.document_repository import DocumentRepository


class TestChatRepository:
    """ChatRepositoryのテスト。"""

    @pytest.mark.asyncio
    async def test_save_and_get(self):
        repo = ChatRepository()
        session = ChatSession(title="テスト")
        await repo.save(session)
        result = await repo.get(session.id)
        assert result.title == "テスト"

    @pytest.mark.asyncio
    async def test_get_not_found(self):
        repo = ChatRepository()
        with pytest.raises(ChatSessionNotFoundError):
            await repo.get("nonexistent")

    @pytest.mark.asyncio
    async def test_list_active(self):
        repo = ChatRepository()
        s1 = ChatSession()
        s2 = ChatSession(is_active=False)
        await repo.save(s1)
        await repo.save(s2)
        active = await repo.list_active()
        assert len(active) == 1

    @pytest.mark.asyncio
    async def test_delete(self):
        repo = ChatRepository()
        session = ChatSession()
        await repo.save(session)
        result = await repo.delete(session.id)
        assert result is True
        assert await repo.count() == 0

    @pytest.mark.asyncio
    async def test_delete_not_found(self):
        repo = ChatRepository()
        result = await repo.delete("nonexistent")
        assert result is False


class TestDocumentRepository:
    """DocumentRepositoryのテスト。"""

    @pytest.mark.asyncio
    async def test_save_and_get(self):
        repo = DocumentRepository()
        doc = Document(content="テスト")
        await repo.save(doc)
        result = await repo.get(doc.id)
        assert result.content == "テスト"

    @pytest.mark.asyncio
    async def test_get_not_found(self):
        repo = DocumentRepository()
        with pytest.raises(DocumentNotFoundError):
            await repo.get("nonexistent")

    @pytest.mark.asyncio
    async def test_list_all(self):
        repo = DocumentRepository()
        await repo.save(Document(content="A"))
        await repo.save(Document(content="B"))
        docs = await repo.list_all()
        assert len(docs) == 2

    @pytest.mark.asyncio
    async def test_exists(self):
        repo = DocumentRepository()
        doc = Document(content="test")
        await repo.save(doc)
        assert await repo.exists(doc.id) is True
        assert await repo.exists("nope") is False

    @pytest.mark.asyncio
    async def test_count(self):
        repo = DocumentRepository()
        assert await repo.count() == 0
        await repo.save(Document(content="x"))
        assert await repo.count() == 1
