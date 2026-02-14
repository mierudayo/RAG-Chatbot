"""FastAPIアプリケーションファクトリ。

ミドルウェアの登録、ルーターのマウント、例外ハンドラの設定を行う。
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.middleware import RateLimitMiddleware, RequestLoggingMiddleware
from src.api.routers import chat, documents, health
from src.core.config import get_settings
from src.core.exceptions import AppError
from src.core.logging import get_logger

logger = get_logger(__name__)


def create_app() -> FastAPI:
    """FastAPIアプリケーションを生成する。"""
    settings = get_settings()

    app = FastAPI(
        title="LLM RAG チャットボット API",
        description=(
            "LLM と RAG(検索拡張生成)を活用したチャットボットプラットフォーム。\n\n"
            "ドキュメントをアップロードし、そのコンテキストに基づいて\n"
            "インテリジェントな対話を行うAPIを提供します。"
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ── CORS ──────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── ミドルウェア ──────────────────────────────────────────
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        RateLimitMiddleware,
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )

    # ── ルーター ──────────────────────────────────────────────
    app.include_router(health.router)
    app.include_router(chat.router, prefix="/api/v1")
    app.include_router(documents.router, prefix="/api/v1")

    # ── 例外ハンドラ ──────────────────────────────────────────
    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        """ドメイン例外をJSONレスポンスに変換する。"""
        status_map = {
            "CHAT_ERROR": 400,
            "VALIDATION_ERROR": 422,
            "RATE_LIMIT_EXCEEDED": 429,
            "LLM_ERROR": 502,
            "RAG_ERROR": 500,
            "VECTOR_STORE_ERROR": 500,
        }
        status_code = status_map.get(exc.code, 500)
        logger.error("アプリケーションエラー", code=exc.code, message=exc.message)
        return JSONResponse(
            status_code=status_code,
            content={"error": exc.message, "code": exc.code},
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(
        request: Request, exc: Exception,
    ) -> JSONResponse:
        """未ハンドル例外をキャッチする。"""
        logger.exception("未ハンドル例外", error=str(exc))
        return JSONResponse(
            status_code=500,
            content={"error": "内部サーバーエラー", "code": "INTERNAL_ERROR"},
        )

    return app


app = create_app()
