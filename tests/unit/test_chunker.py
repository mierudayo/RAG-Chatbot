"""テキストチャンカーのテスト。"""

from __future__ import annotations

from src.models.document import Document, DocumentMetadata, DocumentType
from src.rag.chunker import ChunkStrategy, TextChunker


class TestTextChunker:
    """TextChunkerのテスト。"""

    def test_recursive_split_short_text(self):
        chunker = TextChunker(chunk_size=100, chunk_overlap=0)
        doc = Document(content="短いテキスト")
        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].content == "短いテキスト"

    def test_recursive_split_paragraphs(self):
        chunker = TextChunker(chunk_size=50, chunk_overlap=0)
        text = "段落1です。" * 5 + "\n\n" + "段落2です。" * 5
        doc = Document(content=text)
        chunks = chunker.chunk_document(doc)
        assert len(chunks) >= 2

    def test_chunk_metadata_inherited(self):
        chunker = TextChunker(chunk_size=50, chunk_overlap=0)
        meta = DocumentMetadata(source="test.md", doc_type=DocumentType.MARKDOWN)
        doc = Document(content="テスト " * 30, metadata=meta)
        chunks = chunker.chunk_document(doc)
        assert all(c.metadata.source == "test.md" for c in chunks)

    def test_chunk_index_sequential(self):
        chunker = TextChunker(chunk_size=20, chunk_overlap=0)
        doc = Document(content="あ" * 100)
        chunks = chunker.chunk_document(doc)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_document_id_propagated(self):
        chunker = TextChunker(chunk_size=50, chunk_overlap=10)
        doc = Document(content="テスト" * 20)
        chunks = chunker.chunk_document(doc)
        assert all(c.document_id == doc.id for c in chunks)

    def test_empty_document(self):
        chunker = TextChunker()
        doc = Document(content="")
        assert chunker.chunk_document(doc) == []

    def test_sentence_strategy(self):
        chunker = TextChunker(chunk_size=50, strategy=ChunkStrategy.SENTENCE)
        doc = Document(content="文1です。文2です。文3です。" * 5)
        chunks = chunker.chunk_document(doc)
        assert len(chunks) >= 1

    def test_fixed_strategy(self):
        chunker = TextChunker(chunk_size=10, chunk_overlap=2, strategy=ChunkStrategy.FIXED)
        doc = Document(content="0123456789ABCDEF")
        chunks = chunker.chunk_document(doc)
        assert len(chunks) >= 2

    def test_overlap(self):
        chunker = TextChunker(chunk_size=10, chunk_overlap=3, strategy=ChunkStrategy.FIXED)
        doc = Document(content="a" * 30)
        chunks = chunker.chunk_document(doc)
        # オーバーラップにより隣接チャンクの端が重なる
        assert len(chunks) > 3
