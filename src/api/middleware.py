"""APIミドルウェア。

CORS、レートリミット、リクエストロギングなどのミドルウェアを定義する。
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from src.core.logging import get_logger

logger = get_logger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """リクエスト/レスポンスのロギングミドルウェア。"""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """リクエスト開始・終了をログ出力する。"""
        start = time.perf_counter()
        method = request.method
        path = request.url.path

        logger.info("リクエスト開始", method=method, path=path)

        response = await call_next(request)

        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "リクエスト完了",
            method=method,
            path=path,
            status=response.status_code,
            elapsed_ms=round(elapsed_ms, 2),
        )
        response.headers["X-Process-Time-Ms"] = str(round(elapsed_ms, 2))
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """シンプルなインメモリレートリミットミドルウェア。

    IPアドレスごとにウィンドウ内のリクエスト数を追跡し、
    上限を超えた場合に429レスポンスを返す。
    """

    def __init__(
        self,
        app: object,
        max_requests: int = 60,
        window_seconds: int = 60,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._max_requests = max_requests
        self._window = window_seconds
        self._requests: dict[str, list[float]] = defaultdict(list)

    def _get_client_ip(self, request: Request) -> str:
        """クライアントIPを取得する。"""
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def _cleanup_window(self, ip: str, now: float) -> None:
        """ウィンドウ外の古いリクエストを削除する。"""
        cutoff = now - self._window
        self._requests[ip] = [t for t in self._requests[ip] if t > cutoff]

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """レートリミットを適用する。"""
        if request.url.path in ("/health", "/docs", "/openapi.json"):
            return await call_next(request)

        ip = self._get_client_ip(request)
        now = time.time()
        self._cleanup_window(ip, now)

        if len(self._requests[ip]) >= self._max_requests:
            logger.warning("レートリミット超過", ip=ip)
            return JSONResponse(
                status_code=429,
                content={
                    "error": "レートリミット超過",
                    "code": "RATE_LIMIT_EXCEEDED",
                    "detail": f"{self._window}秒間に{self._max_requests}リクエストまで",
                },
            )

        self._requests[ip].append(now)
        return await call_next(request)
