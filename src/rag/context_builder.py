"""コンテキストビルダー。

検索結果からLLMに渡すコンテキスト文字列を構築する。
トークン数制限を考慮した切り詰め処理も行う。
"""

from __future__ import annotations

from src.core.logging import get_logger
from src.llm.token_counter import TokenCounter
from src.models.document import SearchResult

logger = get_logger(__name__)


class ContextBuilder:
    """検索結果をコンテキスト文字列にフォーマットする。

    Args:
        max_tokens: コンテキストの最大トークン数。
        include_metadata: メタデータ(ソース)を含めるかどうか。
        separator: チャンク間のセパレータ。
    """

    def __init__(
        self,
        max_tokens: int = 2048,
        *,
        include_metadata: bool = True,
        separator: str = "\n\n---\n\n",
    ) -> None:
        self._max_tokens = max_tokens
        self._include_metadata = include_metadata
        self._separator = separator
        self._token_counter = TokenCounter()

    def build(self, results: list[SearchResult]) -> str:
        """検索結果からコンテキスト文字列を構築する。

        Args:
            results: ランク付けされた検索結果リスト。

        Returns:
            フォーマット済みのコンテキスト文字列。
        """
        if not results:
            return ""

        parts: list[str] = []
        current_tokens = 0

        for result in results:
            part = self._format_result(result)
            tokens = self._token_counter.count_tokens(part)

            if current_tokens + tokens > self._max_tokens:
                # トークン上限に達した場合、残りの許容量で切り詰め
                remaining = self._max_tokens - current_tokens
                if remaining > 50:
                    truncated = self._token_counter.truncate_to_token_limit(part, remaining)
                    parts.append(truncated)
                break

            parts.append(part)
            current_tokens += tokens

        context = self._separator.join(parts)
        logger.info(
            "コンテキスト構築完了",
            chunks_used=len(parts),
            total_tokens=self._token_counter.count_tokens(context),
        )
        return context

    def _format_result(self, result: SearchResult) -> str:
        """1件の検索結果をフォーマットする。"""
        lines: list[str] = []

        if self._include_metadata and result.chunk.metadata.source:
            lines.append(f"[出典: {result.chunk.metadata.source}]")

        lines.append(result.chunk.content)
        return "\n".join(lines)

    def build_with_citations(self, results: list[SearchResult]) -> tuple[str, list[dict]]:
        """コンテキストと引用情報を同時に構築する。

        Returns:
            (コンテキスト文字列, 引用情報リスト) のタプル。
        """
        context = self.build(results)
        citations = [
            {
                "rank": r.rank,
                "source": r.chunk.metadata.source,
                "score": round(r.score, 4),
                "chunk_id": r.chunk.id,
            }
            for r in results
        ]
        return context, citations
