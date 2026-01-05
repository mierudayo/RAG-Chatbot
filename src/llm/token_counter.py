"""トークンカウンター。

tiktokenを用いてテキストのトークン数をカウントする。
コンテキストウィンドウの管理やコスト見積もりに使用する。
"""

from __future__ import annotations

from functools import lru_cache

from src.core.logging import get_logger

logger = get_logger(__name__)


class TokenCounter:
    """テキストのトークン数を計算するユーティリティ。

    tiktokenのcl100k_baseエンコーディングをデフォルトで使用する。
    tiktoken未インストール時は文字数ベースの推定値を返す。
    """

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding_name = encoding_name
        self._encoder = None
        self._load_encoder()

    def _load_encoder(self) -> None:
        """tiktokenエンコーダーをロードする。"""
        try:
            import tiktoken
            self._encoder = tiktoken.get_encoding(self._encoding_name)
        except ImportError:
            logger.warning(
                "tiktokenが未インストールのため文字数ベースの推定を使用します"
            )
            self._encoder = None

    def count_tokens(self, text: str) -> int:
        """テキストのトークン数を返す。

        Args:
            text: トークン数を計測するテキスト。

        Returns:
            トークン数。tiktoken未使用時は文字数 / 3 の推定値。
        """
        if not text:
            return 0

        if self._encoder is not None:
            return len(self._encoder.encode(text))

        # フォールバック: 日本語は約1.5文字/トークン、英語は約4文字/トークン
        # 混合テキストの簡易推定として文字数 / 3 を使用
        return max(1, len(text) // 3)

    def count_messages_tokens(
        self,
        messages: list[dict[str, str]],
        *,
        tokens_per_message: int = 4,
        tokens_per_name: int = 1,
    ) -> int:
        """メッセージリストの合計トークン数を返す。

        OpenAI形式のメッセージリストに対応する。
        各メッセージにはオーバーヘッドトークンが加算される。

        Args:
            messages: {"role": ..., "content": ...} 形式のメッセージリスト。
            tokens_per_message: メッセージあたりのオーバーヘッドトークン数。
            tokens_per_name: "name"フィールドのオーバーヘッド。

        Returns:
            合計トークン数。
        """
        total = 0
        for msg in messages:
            total += tokens_per_message
            for key, value in msg.items():
                total += self.count_tokens(str(value))
                if key == "name":
                    total += tokens_per_name
        total += 3  # 応答プライミングトークン
        return total

    def truncate_to_token_limit(self, text: str, max_tokens: int) -> str:
        """テキストを指定トークン数以内に切り詰める。

        Args:
            text: 対象テキスト。
            max_tokens: 最大トークン数。

        Returns:
            切り詰められたテキスト。
        """
        if self.count_tokens(text) <= max_tokens:
            return text

        if self._encoder is not None:
            tokens = self._encoder.encode(text)[:max_tokens]
            return self._encoder.decode(tokens)

        # フォールバック
        estimated_chars = max_tokens * 3
        return text[:estimated_chars]

    def estimate_cost(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        prompt_cost_per_1k: float = 0.0,
        completion_cost_per_1k: float = 0.0,
    ) -> float:
        """トークン数からAPIコストを見積もる。

        Args:
            prompt_tokens: プロンプトトークン数。
            completion_tokens: 生成トークン数。
            prompt_cost_per_1k: プロンプト1kトークンあたりのコスト。
            completion_cost_per_1k: 生成1kトークンあたりのコスト。

        Returns:
            推定コスト(USD)。
        """
        return (
            (prompt_tokens / 1000) * prompt_cost_per_1k
            + (completion_tokens / 1000) * completion_cost_per_1k
        )
