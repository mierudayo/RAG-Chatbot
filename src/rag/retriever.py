"""ベクトル検索リトリーバー。"""

from __future__ import annotations

from src.core.logging import get_logger
from src.models.document import SearchResult
from src.vectorstore.base import BaseVectorStore

logger = get_logger(__name__)


class VectorRetriever:
    """ベクトルストアを用いたリトリーバー。

    Args:
        vector_store: ベクトルストア実装。
        top_k: 検索で返す上位件数。
        score_threshold: 最低スコア閾値。
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> None:
        self._store = vector_store
        self._top_k = top_k
        self._score_threshold = score_threshold

    async def retrieve(
        self,
        query_embedding: list[float],
        *,
        collection: str = "default",
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """クエリ埋め込みでベクトル検索を実行する。

        Args:
            query_embedding: クエリの埋め込みベクトル。
            collection: 検索対象コレクション。
            top_k: 返す件数(Noneならデフォルト値)。

        Returns:
            スコア閾値を超えた検索結果のリスト。
        """
        k = top_k or self._top_k
        results = await self._store.search(
            query_embedding, collection=collection, top_k=k,
        )

        # スコア閾値によるフィルタリング
        filtered = [r for r in results if r.score >= self._score_threshold]

        logger.info(
            "検索完了",
            total=len(results),
            filtered=len(filtered),
            collection=collection,
        )
        return filtered
