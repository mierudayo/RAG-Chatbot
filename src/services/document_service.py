"""ドキュメントサービス。

ドキュメントの取り込み・チャンキング・ベクトル化・ストア登録を一括管理する。
"""

from __future__ import annotations

from src.core.exceptions import DocumentIngestionError
from src.core.logging import get_logger
from src.models.document import Document, DocumentChunk, DocumentMetadata
from src.rag.chunker import TextChunker
from src.services.embedding_service import EmbeddingService
from src.vectorstore.base import BaseVectorStore

logger = get_logger(__name__)


class DocumentService:
    """ドキュメント管理サービス。

    Args:
        vector_store: ベクトルストア。
        embedding_service: 埋め込みサービス。
        chunker: テキストチャンカー。
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedding_service: EmbeddingService,
        chunker: TextChunker,
    ) -> None:
        self._store = vector_store
        self._embedder = embedding_service
        self._chunker = chunker

    async def ingest_document(
        self,
        content: str,
        metadata: DocumentMetadata | None = None,
        *,
        collection: str = "default",
    ) -> Document:
        """ドキュメントを取り込みベクトルストアに登録する。

        Args:
            content: ドキュメント本文。
            metadata: メタデータ。
            collection: 登録先コレクション名。

        Returns:
            作成されたDocumentオブジェクト。
        """
        doc = Document(content=content, metadata=metadata or DocumentMetadata())
        logger.info("ドキュメント取り込み開始", doc_id=doc.id, chars=doc.char_count)

        try:
            # 1. チャンキング
            chunks = self._chunker.chunk_document(doc)
            if not chunks:
                raise DocumentIngestionError("チャンクが生成されませんでした")

            # 2. 埋め込み生成
            texts = [c.content for c in chunks]
            embeddings = await self._embedder.embed_batch(texts)
            for chunk, emb in zip(chunks, embeddings):
                chunk.embedding = emb

            # 3. ベクトルストアに登録
            count = await self._store.add_chunks(chunks, collection=collection)

            logger.info("ドキュメント取り込み完了", doc_id=doc.id, chunks=count)
            return doc

        except Exception as e:
            if isinstance(e, DocumentIngestionError):
                raise
            raise DocumentIngestionError(str(e)) from e

    async def ingest_batch(
        self,
        documents: list[tuple[str, DocumentMetadata | None]],
        *,
        collection: str = "default",
    ) -> list[Document]:
        """複数ドキュメントを一括取り込みする。"""
        results: list[Document] = []
        for content, meta in documents:
            doc = await self.ingest_document(content, meta, collection=collection)
            results.append(doc)
        return results

    async def delete_document(self, document_id: str, *, collection: str = "default") -> int:
        """ドキュメントを削除する。"""
        count = await self._store.delete_by_document_id(document_id, collection)
        logger.info("ドキュメント削除", doc_id=document_id, deleted_chunks=count)
        return count

    async def get_collection_stats(self, collection: str = "default") -> dict[str, int]:
        """コレクションの統計情報を取得する。"""
        return await self._store.get_collection_stats(collection)
