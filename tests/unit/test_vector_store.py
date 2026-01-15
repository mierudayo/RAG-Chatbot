"""ベクトルストアのテスト。"""

from __future__ import annotations

import pytest

from src.models.document import DocumentChunk, DocumentMetadata
from src.vectorstore.base import BaseVectorStore
from src.vectorstore.chroma_store import ChromaVectorStore
from src.vectorstore.faiss_store import FAISSVectorStore


class TestBaseVectorStore:
    """BaseVectorStoreが抽象クラスであることを検証。"""

    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            BaseVectorStore()


def _make_chunk(doc_id: str, content: str, idx: int, embedding: list[float] | None = None):
    return DocumentChunk(
        document_id=doc_id,
        content=content,
        chunk_index=idx,
        metadata=DocumentMetadata(source="test.txt"),
        embedding=embedding,
    )


class TestChromaVectorStore:
    """ChromaVectorStoreのテスト。"""

    @pytest.fixture
    def store(self, tmp_path):
        return ChromaVectorStore(persist_dir=str(tmp_path / "chroma"))

    @pytest.mark.asyncio
    async def test_add_and_search(self, store):
        chunks = [
            _make_chunk("d1", "Pythonは人気のあるプログラミング言語です", 0),
            _make_chunk("d1", "機械学習に広く使われています", 1),
        ]
        count = await store.add_chunks(chunks, collection="test")
        assert count == 2

        stats = await store.get_collection_stats("test")
        assert stats["total_chunks"] == 2

    @pytest.mark.asyncio
    async def test_add_empty(self, store):
        count = await store.add_chunks([], collection="test")
        assert count == 0

    @pytest.mark.asyncio
    async def test_delete_by_document_id(self, store):
        chunks = [
            _make_chunk("d1", "chunk1", 0),
            _make_chunk("d2", "chunk2", 0),
        ]
        await store.add_chunks(chunks, collection="test")
        deleted = await store.delete_by_document_id("d1", collection="test")
        assert deleted == 1

    @pytest.mark.asyncio
    async def test_clear_collection(self, store):
        chunks = [_make_chunk("d1", "data", 0)]
        await store.add_chunks(chunks, collection="test")
        await store.clear_collection("test")
        stats = await store.get_collection_stats("test")
        assert stats["total_chunks"] == 0


class TestFAISSVectorStore:
    """FAISSVectorStoreのテスト。"""

    @pytest.fixture
    def store(self, tmp_path):
        return FAISSVectorStore(index_dir=str(tmp_path / "faiss"), dimension=4)

    @pytest.mark.asyncio
    async def test_add_and_stats(self, store):
        chunks = [
            _make_chunk("d1", "テスト1", 0, embedding=[0.1, 0.2, 0.3, 0.4]),
            _make_chunk("d1", "テスト2", 1, embedding=[0.5, 0.6, 0.7, 0.8]),
        ]
        count = await store.add_chunks(chunks, collection="test")
        assert count == 2

        stats = await store.get_collection_stats("test")
        assert stats["total_chunks"] == 2

    @pytest.mark.asyncio
    async def test_search(self, store):
        chunks = [
            _make_chunk("d1", "Python言語", 0, embedding=[1.0, 0.0, 0.0, 0.0]),
            _make_chunk("d1", "Java言語", 1, embedding=[0.0, 1.0, 0.0, 0.0]),
        ]
        await store.add_chunks(chunks, collection="test")
        results = await store.search([1.0, 0.0, 0.0, 0.0], collection="test", top_k=2)
        assert len(results) == 2
        assert results[0].chunk.content == "Python言語"

    @pytest.mark.asyncio
    async def test_search_empty_index(self, store):
        results = await store.search([0.1, 0.2, 0.3, 0.4], collection="test", top_k=5)
        assert results == []

    @pytest.mark.asyncio
    async def test_clear_collection(self, store):
        chunks = [_make_chunk("d1", "t", 0, embedding=[0.1, 0.2, 0.3, 0.4])]
        await store.add_chunks(chunks, collection="test")
        await store.clear_collection("test")
        stats = await store.get_collection_stats("test")
        assert stats["total_chunks"] == 0

    @pytest.mark.asyncio
    async def test_add_without_embedding_raises(self, store):
        chunks = [_make_chunk("d1", "no-emb", 0)]
        with pytest.raises(Exception, match="embedding"):
            await store.add_chunks(chunks, collection="test")
