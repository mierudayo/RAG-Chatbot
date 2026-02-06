"""リトリーバーのテスト。"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from src.models.document import DocumentChunk, SearchResult
from src.rag.retriever import VectorRetriever


def _make_result(score: float, rank: int = 1) -> SearchResult:
    chunk = DocumentChunk(document_id="d", content="test", chunk_index=0)
    return SearchResult(chunk=chunk, score=score, rank=rank)


class TestVectorRetriever:
    """VectorRetrieverのテスト。"""

    @pytest.mark.asyncio
    async def test_retrieve_basic(self):
        mock_store = AsyncMock()
        mock_store.search.return_value = [_make_result(0.9), _make_result(0.8)]

        retriever = VectorRetriever(mock_store, top_k=5)
        results = await retriever.retrieve([0.1, 0.2])
        assert len(results) == 2
        mock_store.search.assert_called_once()

    @pytest.mark.asyncio
    async def test_retrieve_with_threshold(self):
        mock_store = AsyncMock()
        mock_store.search.return_value = [
            _make_result(0.9),
            _make_result(0.3),
            _make_result(0.1),
        ]

        retriever = VectorRetriever(mock_store, top_k=5, score_threshold=0.5)
        results = await retriever.retrieve([0.1])
        assert len(results) == 1
        assert results[0].score == 0.9

    @pytest.mark.asyncio
    async def test_retrieve_empty(self):
        mock_store = AsyncMock()
        mock_store.search.return_value = []

        retriever = VectorRetriever(mock_store)
        results = await retriever.retrieve([0.1])
        assert results == []

    @pytest.mark.asyncio
    async def test_custom_top_k(self):
        mock_store = AsyncMock()
        mock_store.search.return_value = []

        retriever = VectorRetriever(mock_store, top_k=3)
        await retriever.retrieve([0.1], top_k=10)
        mock_store.search.assert_called_once_with([0.1], collection="default", top_k=10)
