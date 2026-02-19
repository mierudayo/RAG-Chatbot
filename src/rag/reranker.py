"""リランカー。

初回検索結果をクロスエンコーダーで再スコアリングし、
精度を向上させる。
"""

from __future__ import annotations

from src.core.logging import get_logger
from src.models.document import SearchResult

logger = get_logger(__name__)


class CrossEncoderReranker:
    """クロスエンコーダーベースのリランカー。

    Args:
        model_name: sentence-transformersのクロスエンコーダーモデル名。
        device: 推論デバイス。
        top_n: リランク後に返す上位N件。
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        top_n: int = 3,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._top_n = top_n
        self._model = None

    def _load_model(self) -> None:
        """クロスエンコーダーモデルを遅延ロードする。"""
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self._model_name, device=self._device)
            logger.info("リランカーモデルをロード", model=self._model_name)
        except ImportError:
            logger.warning("sentence-transformers未インストール、スコアベースフォールバック")

    async def rerank(
        self,
        query: str,
        results: list[SearchResult],
        *,
        top_n: int | None = None,
    ) -> list[SearchResult]:
        """検索結果をクエリとの関連性でリランクする。

        Args:
            query: ユーザーのクエリ文字列。
            results: 初回検索の結果リスト。
            top_n: 返す上位件数(Noneならデフォルト値)。

        Returns:
            リランク済みの検索結果(スコア降順)。
        """
        if not results:
            return []

        n = top_n or self._top_n
        self._load_model()

        if self._model is not None:
            pairs = [(query, r.chunk.content) for r in results]
            scores = self._model.predict(pairs)

            for result, score in zip(results, scores, strict=False):
                result.score = float(score)
        # else: 元のスコアをそのまま使用

        sorted_results = sorted(results, key=lambda r: r.score, reverse=True)[:n]
        for i, r in enumerate(sorted_results):
            r.rank = i + 1

        logger.info("リランク完了", input=len(results), output=len(sorted_results))
        return sorted_results
