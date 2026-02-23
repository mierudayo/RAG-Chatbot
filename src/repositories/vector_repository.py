"""ベクトルリポジトリ。

ベクトルストアの操作を抽象化するリポジトリ層。
"""

from __future__ import annotations

from src.core.logging import get_logger
from src.models.document import DocumentChunk, SearchResult
from src.vectorstore.base import BaseVectorStore

logger = get_logger(__name__)


class VectorRepository:
    """ベクトル検索操作のリポジトリ。"""

    def __init__(self, store: BaseVectorStore) -> None:
        self._store = store

    async def add(self, chunks: list[DocumentChunk], collection: str = "default") -> int:
        return await self._store.add_chunks(chunks, collection)

    async def search(
        self,
        query_embedding: list[float],
        *,
        collection: str = "default",
        top_k: int = 5,
    ) -> list[SearchResult]:
        return await self._store.search(query_embedding, collection=collection, top_k=top_k)

    async def delete_document(self, document_id: str, collection: str = "default") -> int:
        return await self._store.delete_by_document_id(document_id, collection)

    async def stats(self, collection: str = "default") -> dict[str, int]:
        return await self._store.get_collection_stats(collection)

    async def clear(self, collection: str = "default") -> None:
        await self._store.clear_collection(collection)
