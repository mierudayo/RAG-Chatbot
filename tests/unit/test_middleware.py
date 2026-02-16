"""ミドルウェアのテスト。"""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.api.middleware import RateLimitMiddleware


class TestRateLimitMiddleware:
    """RateLimitMiddlewareのテスト。"""

    def test_cleanup_window(self) -> None:
        """古いリクエストが削除されることを確認する。"""
        middleware = RateLimitMiddleware(app=MagicMock(), max_requests=5, window_seconds=10)
        now = time.time()
        middleware._requests["127.0.0.1"] = [now - 20, now - 15, now - 5, now - 1]
        middleware._cleanup_window("127.0.0.1", now)
        assert len(middleware._requests["127.0.0.1"]) == 2

    def test_get_client_ip_forwarded(self) -> None:
        """X-Forwarded-Forヘッダーからのクライアント取得を確認する。"""
        middleware = RateLimitMiddleware(app=MagicMock())
        request = MagicMock()
        request.headers = {"X-Forwarded-For": "1.2.3.4, 5.6.7.8"}
        assert middleware._get_client_ip(request) == "1.2.3.4"

    def test_get_client_ip_direct(self) -> None:
        """直接接続のクライアントIP取得を確認する。"""
        middleware = RateLimitMiddleware(app=MagicMock())
        request = MagicMock()
        request.headers = {}
        request.client.host = "192.168.1.1"
        assert middleware._get_client_ip(request) == "192.168.1.1"
