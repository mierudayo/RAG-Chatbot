"""ベクトルストア抽象基底クラス。"""

from __future__ import annotations

import abc

from src.models.document import DocumentChunk, SearchResult


class BaseVectorStore(abc.ABC):
    """ベクトルストアの統一インタフェース。"""

    @abc.abstractmethod
    async def add_chunks(self, chunks: list[DocumentChunk], collection: str = "default") -> int:
        """チャンクをベクトルストアに追加する。

        Args:
            chunks: 追加するドキュメントチャンクのリスト。
            collection: コレクション名。

        Returns:
            追加されたチャンク数。
        """

    @abc.abstractmethod
    async def search(
        self,
        query_embedding: list[float],
        *,
        collection: str = "default",
        top_k: int = 5,
    ) -> list[SearchResult]:
        """類似度検索を実行する。

        Args:
            query_embedding: クエリの埋め込みベクトル。
            collection: 検索対象コレクション名。
            top_k: 返却する上位件数。

        Returns:
            検索結果のリスト(スコア降順)。
        """

    @abc.abstractmethod
    async def delete_by_document_id(self, document_id: str, collection: str = "default") -> int:
        """ドキュメントIDに紐づくチャンクを削除する。

        Args:
            document_id: 削除対象のドキュメントID。
            collection: コレクション名。

        Returns:
            削除されたチャンク数。
        """

    @abc.abstractmethod
    async def get_collection_stats(self, collection: str = "default") -> dict[str, int]:
        """コレクションの統計情報を取得する。

        Returns:
            チャンク数などの統計情報辞書。
        """

    @abc.abstractmethod
    async def clear_collection(self, collection: str = "default") -> None:
        """コレクション内の全データを削除する。"""
