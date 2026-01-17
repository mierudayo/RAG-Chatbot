"""ChromaDB ベクトルストア実装。"""

from __future__ import annotations

from pathlib import Path

from src.core.exceptions import CollectionNotFoundError, VectorStoreError
from src.core.logging import get_logger
from src.models.document import DocumentChunk, DocumentMetadata, SearchResult
from src.vectorstore.base import BaseVectorStore

logger = get_logger(__name__)


class ChromaVectorStore(BaseVectorStore):
    """ChromaDBを用いたベクトルストア。

    Args:
        persist_dir: 永続化ディレクトリパス。
    """

    def __init__(self, persist_dir: str | Path = "./chroma_data") -> None:
        self._persist_dir = str(persist_dir)
        self._client = None
        self._collections: dict[str, object] = {}

    def _get_client(self):
        """ChromaDBクライアントを遅延初期化する。"""
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=self._persist_dir)
            logger.info("ChromaDB初期化完了", persist_dir=self._persist_dir)
        return self._client

    def _get_collection(self, name: str):
        """コレクションを取得または作成する。"""
        if name not in self._collections:
            client = self._get_client()
            self._collections[name] = client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[name]

    async def add_chunks(self, chunks: list[DocumentChunk], collection: str = "default") -> int:
        """チャンクをChromaDBに追加する。"""
        if not chunks:
            return 0

        col = self._get_collection(collection)
        ids = [c.id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [
            {
                "document_id": c.document_id,
                "chunk_index": c.chunk_index,
                "source": c.metadata.source,
            }
            for c in chunks
        ]

        embeddings = None
        if chunks[0].embedding is not None:
            embeddings = [c.embedding for c in chunks]

        try:
            col.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
            logger.info("チャンク追加完了", count=len(chunks), collection=collection)
            return len(chunks)
        except Exception as e:
            raise VectorStoreError(f"チャンクの追加に失敗: {e}") from e

    async def search(
        self,
        query_embedding: list[float],
        *,
        collection: str = "default",
        top_k: int = 5,
    ) -> list[SearchResult]:
        """ChromaDBで類似度検索を実行する。"""
        col = self._get_collection(collection)
        try:
            results = col.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            raise VectorStoreError(f"検索に失敗: {e}") from e

        search_results: list[SearchResult] = []
        if not results["ids"][0]:
            return search_results

        for i, (doc_id, doc, meta, dist) in enumerate(zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            chunk = DocumentChunk(
                id=doc_id,
                document_id=meta.get("document_id", ""),
                content=doc,
                chunk_index=meta.get("chunk_index", 0),
                metadata=DocumentMetadata(source=meta.get("source", "")),
            )
            # ChromaDBのcosine距離 → 類似度に変換
            score = max(0.0, 1.0 - dist)
            search_results.append(SearchResult(chunk=chunk, score=score, rank=i + 1))

        return search_results

    async def delete_by_document_id(self, document_id: str, collection: str = "default") -> int:
        """ドキュメントIDでチャンクを削除する。"""
        col = self._get_collection(collection)
        try:
            existing = col.get(where={"document_id": document_id})
            if not existing["ids"]:
                return 0
            col.delete(ids=existing["ids"])
            return len(existing["ids"])
        except Exception as e:
            raise VectorStoreError(f"削除に失敗: {e}") from e

    async def get_collection_stats(self, collection: str = "default") -> dict[str, int]:
        """コレクション統計を返す。"""
        col = self._get_collection(collection)
        return {"total_chunks": col.count()}

    async def clear_collection(self, collection: str = "default") -> None:
        """コレクションをクリアする。"""
        client = self._get_client()
        try:
            client.delete_collection(collection)
            self._collections.pop(collection, None)
        except Exception:
            pass
