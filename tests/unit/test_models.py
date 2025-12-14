"""データモデルのテスト。"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pytest

from src.models.chat import ChatMessage, ChatSession, MessageRole
from src.models.document import Document, DocumentChunk, DocumentMetadata, DocumentType, SearchResult
from src.models.user import User, UserPreferences


class TestChatMessage:
    """ChatMessageのテスト。"""

    def test_create_message(self):
        msg = ChatMessage(role=MessageRole.USER, content="こんにちは")
        assert msg.role == MessageRole.USER
        assert msg.content == "こんにちは"
        assert msg.id is not None

    def test_default_timestamp(self):
        msg = ChatMessage(role=MessageRole.ASSISTANT, content="応答")
        assert isinstance(msg.timestamp, datetime)

    def test_metadata(self):
        msg = ChatMessage(
            role=MessageRole.USER,
            content="質問",
            metadata={"source": "web"},
        )
        assert msg.metadata["source"] == "web"

    def test_source_chunks(self):
        msg = ChatMessage(
            role=MessageRole.ASSISTANT,
            content="回答",
            source_chunks=["chunk-1", "chunk-2"],
        )
        assert len(msg.source_chunks) == 2


class TestChatSession:
    """ChatSessionのテスト。"""

    def test_create_session(self):
        session = ChatSession(title="テストセッション")
        assert session.title == "テストセッション"
        assert session.is_active is True
        assert session.message_count == 0

    def test_add_message(self):
        session = ChatSession()
        msg = session.add_message(MessageRole.USER, "テスト")
        assert session.message_count == 1
        assert msg.content == "テスト"

    def test_get_recent_messages(self):
        session = ChatSession()
        for i in range(30):
            session.add_message(MessageRole.USER, f"メッセージ{i}")
        recent = session.get_recent_messages(limit=10)
        assert len(recent) == 10
        assert recent[0].content == "メッセージ20"

    def test_clear_history(self):
        session = ChatSession()
        session.add_message(MessageRole.SYSTEM, "システム")
        session.add_message(MessageRole.USER, "ユーザー")
        session.add_message(MessageRole.ASSISTANT, "AI")
        session.clear_history()
        assert session.message_count == 1
        assert session.messages[0].role == MessageRole.SYSTEM

    def test_total_tokens(self):
        session = ChatSession()
        session.add_message(MessageRole.USER, "質問", token_count=10)
        session.add_message(MessageRole.ASSISTANT, "回答", token_count=20)
        assert session.total_tokens == 30

    def test_rag_settings(self):
        session = ChatSession(rag_enabled=False, collection_name="my-docs")
        assert session.rag_enabled is False
        assert session.collection_name == "my-docs"


class TestDocument:
    """Documentのテスト。"""

    def test_create_document(self):
        doc = Document(content="サンプルテキスト")
        assert doc.content == "サンプルテキスト"
        assert doc.id is not None

    def test_content_hash(self):
        doc1 = Document(content="同じテキスト")
        doc2 = Document(content="同じテキスト")
        assert doc1.content_hash == doc2.content_hash

    def test_different_content_hash(self):
        doc1 = Document(content="テキストA")
        doc2 = Document(content="テキストB")
        assert doc1.content_hash != doc2.content_hash

    def test_char_count(self):
        doc = Document(content="12345")
        assert doc.char_count == 5

    def test_word_count(self):
        doc = Document(content="hello world foo")
        assert doc.word_count == 3

    def test_metadata(self):
        meta = DocumentMetadata(
            source="file.txt",
            author="miruky",
            doc_type=DocumentType.MARKDOWN,
            tags=["python", "ml"],
        )
        doc = Document(content="テスト", metadata=meta)
        assert doc.metadata.source == "file.txt"
        assert doc.metadata.doc_type == DocumentType.MARKDOWN


class TestDocumentChunk:
    """DocumentChunkのテスト。"""

    def test_create_chunk(self):
        chunk = DocumentChunk(
            document_id="doc-1",
            content="チャンク内容",
            chunk_index=0,
            start_char=0,
            end_char=6,
        )
        assert chunk.document_id == "doc-1"
        assert chunk.chunk_index == 0

    def test_chunk_hash(self):
        c1 = DocumentChunk(document_id="d", content="テスト", chunk_index=0)
        c2 = DocumentChunk(document_id="d", content="テスト", chunk_index=1)
        assert c1.content_hash == c2.content_hash

    def test_char_count(self):
        chunk = DocumentChunk(document_id="d", content="ABC", chunk_index=0)
        assert chunk.char_count == 3


class TestSearchResult:
    """SearchResultのテスト。"""

    def test_is_relevant_high_score(self):
        chunk = DocumentChunk(document_id="d", content="t", chunk_index=0)
        result = SearchResult(chunk=chunk, score=0.85, rank=1)
        assert result.is_relevant is True

    def test_is_relevant_low_score(self):
        chunk = DocumentChunk(document_id="d", content="t", chunk_index=0)
        result = SearchResult(chunk=chunk, score=0.3, rank=5)
        assert result.is_relevant is False


class TestUser:
    """Userのテスト。"""

    def test_create_user(self):
        user = User(username="test_user")
        assert user.username == "test_user"
        assert user.is_active is True

    def test_user_preferences(self):
        prefs = UserPreferences(temperature=0.5, max_tokens=1024, theme="dark")
        user = User(username="test", preferences=prefs)
        assert user.preferences.temperature == 0.5
        assert user.preferences.theme == "dark"

    def test_default_preferences(self):
        user = User(username="test")
        assert user.preferences.llm_provider == "ollama"
        assert user.preferences.language == "ja"
