"""FAISS ベクトルストア実装。

Facebook AI Similarity Search を用いた高速なベクトル検索。
大規模データセットに対して効率的なANN(近似最近傍)検索を提供する。
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from src.core.exceptions import VectorStoreError
from src.core.logging import get_logger
from src.models.document import DocumentChunk, DocumentMetadata, SearchResult
from src.vectorstore.base import BaseVectorStore

logger = get_logger(__name__)


class FAISSVectorStore(BaseVectorStore):
    """FAISSベースのベクトルストア。

    Args:
        index_dir: インデックス永続化ディレクトリ。
        dimension: 埋め込みベクトルの次元数。
    """

    def __init__(self, index_dir: str | Path = "./faiss_index", dimension: int = 384) -> None:
        self._index_dir = Path(index_dir)
        self._dimension = dimension
        self._indices: dict[str, object] = {}
        self._metadata_store: dict[str, list[dict]] = {}  # collection -> [metadata]
        self._chunk_store: dict[str, list[DocumentChunk]] = {}

    def _get_index(self, collection: str):
        """FAISSインデックスを取得または作成する。"""
        if collection not in self._indices:
            import faiss

            index_path = self._index_dir / f"{collection}.index"
            meta_path = self._index_dir / f"{collection}.meta.json"

            if index_path.exists():
                self._indices[collection] = faiss.read_index(str(index_path))
                if meta_path.exists():
                    with open(meta_path) as f:
                        self._metadata_store[collection] = json.load(f)
                logger.info("FAISSインデックスをロード", collection=collection)
            else:
                self._indices[collection] = faiss.IndexFlatIP(self._dimension)
                self._metadata_store[collection] = []
                logger.info("FAISSインデックスを作成", collection=collection, dim=self._dimension)

            self._chunk_store.setdefault(collection, [])

        return self._indices[collection]

    def _save_index(self, collection: str) -> None:
        """インデックスとメタデータをディスクに永続化する。"""
        import faiss

        self._index_dir.mkdir(parents=True, exist_ok=True)
        index_path = self._index_dir / f"{collection}.index"
        meta_path = self._index_dir / f"{collection}.meta.json"

        faiss.write_index(self._indices[collection], str(index_path))
        with open(meta_path, "w") as f:
            json.dump(self._metadata_store.get(collection, []), f, ensure_ascii=False)

    async def add_chunks(self, chunks: list[DocumentChunk], collection: str = "default") -> int:
        """チャンクをFAISSインデックスに追加する。"""
        if not chunks:
            return 0

        index = self._get_index(collection)
        embeddings = []
        for chunk in chunks:
            if chunk.embedding is None:
                raise VectorStoreError("FAISSストアにはembeddingが必須です")
            embeddings.append(chunk.embedding)

        vectors = np.array(embeddings, dtype=np.float32)
        # 内積検索のためL2正規化
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        vectors = vectors / norms

        index.add(vectors)

        for chunk in chunks:
            self._metadata_store.setdefault(collection, []).append({
                "id": chunk.id,
                "document_id": chunk.document_id,
                "chunk_index": chunk.chunk_index,
                "source": chunk.metadata.source,
                "content": chunk.content,
            })
            self._chunk_store.setdefault(collection, []).append(chunk)

        self._save_index(collection)
        logger.info("FAISS追加完了", count=len(chunks), collection=collection)
        return len(chunks)

    async def search(
        self,
        query_embedding: list[float],
        *,
        collection: str = "default",
        top_k: int = 5,
    ) -> list[SearchResult]:
        """FAISS近似最近傍検索を実行する。"""
        index = self._get_index(collection)

        if index.ntotal == 0:
            return []

        query = np.array([query_embedding], dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        k = min(top_k, index.ntotal)
        scores, indices = index.search(query, k)

        results: list[SearchResult] = []
        metadata_list = self._metadata_store.get(collection, [])

        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx < 0 or idx >= len(metadata_list):
                continue

            meta = metadata_list[idx]
            chunk = DocumentChunk(
                id=meta["id"],
                document_id=meta["document_id"],
                content=meta.get("content", ""),
                chunk_index=meta["chunk_index"],
                metadata=DocumentMetadata(source=meta.get("source", "")),
            )
            results.append(SearchResult(
                chunk=chunk,
                score=float(max(0.0, score)),
                rank=rank + 1,
            ))

        return results

    async def delete_by_document_id(self, document_id: str, collection: str = "default") -> int:
        """ドキュメントIDでチャンクを削除する(インデックス再構築)。"""
        import faiss

        metadata_list = self._metadata_store.get(collection, [])
        keep_indices = [
            i for i, m in enumerate(metadata_list) if m["document_id"] != document_id
        ]
        removed = len(metadata_list) - len(keep_indices)

        if removed == 0:
            return 0

        # メタデータフィルタリング
        self._metadata_store[collection] = [metadata_list[i] for i in keep_indices]

        # インデックス再構築
        old_index = self._indices[collection]
        if hasattr(old_index, "reconstruct"):
            new_index = faiss.IndexFlatIP(self._dimension)
            for i in keep_indices:
                vec = old_index.reconstruct(i)
                new_index.add(np.array([vec], dtype=np.float32))
            self._indices[collection] = new_index

        self._save_index(collection)
        return removed

    async def get_collection_stats(self, collection: str = "default") -> dict[str, int]:
        index = self._get_index(collection)
        return {"total_chunks": index.ntotal}

    async def clear_collection(self, collection: str = "default") -> None:
        import faiss

        self._indices[collection] = faiss.IndexFlatIP(self._dimension)
        self._metadata_store[collection] = []
        self._chunk_store[collection] = []

        index_path = self._index_dir / f"{collection}.index"
        meta_path = self._index_dir / f"{collection}.meta.json"
        index_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
