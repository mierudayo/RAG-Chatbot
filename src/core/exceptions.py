"""アプリケーション例外定義。

ドメイン固有の例外クラスを階層的に定義し、
API層でのエラーハンドリングを統一する。
"""

from __future__ import annotations


class AppError(Exception):
    """アプリケーション基底例外。

    すべてのドメイン例外はこのクラスを継承する。
    """

    def __init__(self, message: str, *, code: str = "APP_ERROR") -> None:
        self.message = message
        self.code = code
        super().__init__(message)


# ── LLM関連例外 ────────────────────────────────────────────


class LLMError(AppError):
    """LLM呼び出し全般のエラー。"""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="LLM_ERROR")


class LLMConnectionError(LLMError):
    """LLMプロバイダーへの接続失敗。"""

    def __init__(self, provider: str, detail: str = "") -> None:
        msg = f"{provider}への接続に失敗しました"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


class LLMGenerationError(LLMError):
    """LLMの応答生成に失敗。"""

    def __init__(self, detail: str = "") -> None:
        msg = "応答の生成に失敗しました"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


class LLMTokenLimitError(LLMError):
    """トークン数がコンテキストウィンドウを超過。"""

    def __init__(self, token_count: int, max_tokens: int) -> None:
        super().__init__(
            f"トークン数 ({token_count}) がコンテキストウィンドウ "
            f"({max_tokens}) を超過しています"
        )


# ── RAG関連例外 ─────────────────────────────────────────────


class RAGError(AppError):
    """RAGパイプライン全般のエラー。"""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="RAG_ERROR")


class DocumentNotFoundError(RAGError):
    """指定されたドキュメントが見つからない。"""

    def __init__(self, document_id: str) -> None:
        super().__init__(f"ドキュメントが見つかりません: {document_id}")


class DocumentIngestionError(RAGError):
    """ドキュメントの取り込みに失敗。"""

    def __init__(self, detail: str = "") -> None:
        msg = "ドキュメントの取り込みに失敗しました"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


class EmbeddingError(RAGError):
    """埋め込みベクトルの生成に失敗。"""

    def __init__(self, detail: str = "") -> None:
        msg = "埋め込みベクトルの生成に失敗しました"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


# ── ベクトルストア関連例外 ──────────────────────────────────


class VectorStoreError(AppError):
    """ベクトルストア操作のエラー。"""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="VECTOR_STORE_ERROR")


class CollectionNotFoundError(VectorStoreError):
    """コレクションが存在しない。"""

    def __init__(self, collection_name: str) -> None:
        super().__init__(f"コレクションが見つかりません: {collection_name}")


# ── チャット関連例外 ────────────────────────────────────────


class ChatError(AppError):
    """チャット操作のエラー。"""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="CHAT_ERROR")


class ChatSessionNotFoundError(ChatError):
    """チャットセッションが存在しない。"""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"チャットセッションが見つかりません: {session_id}")


# ── バリデーション例外 ──────────────────────────────────────


class ValidationError(AppError):
    """入力バリデーションエラー。"""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="VALIDATION_ERROR")


class RateLimitExceededError(AppError):
    """レートリミット超過。"""

    def __init__(self) -> None:
        super().__init__(
            "リクエスト数が上限を超えました。しばらく待ってから再試行してください",
            code="RATE_LIMIT_EXCEEDED",
        )
