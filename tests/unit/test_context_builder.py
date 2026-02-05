"""コンテキストビルダーのテスト。"""

from __future__ import annotations

import pytest

from src.models.document import DocumentChunk, DocumentMetadata, SearchResult
from src.rag.context_builder import ContextBuilder


def _result(content: str, source: str = "", score: float = 0.9, rank: int = 1) -> SearchResult:
    chunk = DocumentChunk(
        document_id="d",
        content=content,
        chunk_index=0,
        metadata=DocumentMetadata(source=source),
    )
    return SearchResult(chunk=chunk, score=score, rank=rank)


class TestContextBuilder:
    """ContextBuilderのテスト。"""

    def test_build_basic(self):
        builder = ContextBuilder(max_tokens=10000)
        results = [_result("テスト1", "doc.txt"), _result("テスト2", "doc2.txt")]
        context = builder.build(results)
        assert "テスト1" in context
        assert "テスト2" in context

    def test_build_with_metadata(self):
        builder = ContextBuilder(include_metadata=True)
        results = [_result("内容", "source.md")]
        context = builder.build(results)
        assert "[出典: source.md]" in context

    def test_build_without_metadata(self):
        builder = ContextBuilder(include_metadata=False)
        results = [_result("内容", "source.md")]
        context = builder.build(results)
        assert "出典" not in context

    def test_build_empty_results(self):
        builder = ContextBuilder()
        assert builder.build([]) == ""

    def test_build_with_citations(self):
        builder = ContextBuilder()
        results = [_result("テスト", "src.txt", score=0.85, rank=1)]
        context, citations = builder.build_with_citations(results)
        assert len(citations) == 1
        assert citations[0]["source"] == "src.txt"
        assert citations[0]["score"] == 0.85
