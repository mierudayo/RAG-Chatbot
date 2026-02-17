"""API統合テスト。

FastAPIのTestClientを使用してエンドポイントをテストする。
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.dependencies import ServiceContainer


@pytest.fixture()
def client() -> TestClient:
    """テスト用FastAPIクライアントを生成する。"""
    ServiceContainer.reset()
    app = create_app()
    return TestClient(app)


class TestHealthEndpoint:
    """ヘルスチェックエンドポイントのテスト。"""

    def test_health_ok(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["version"] == "1.0.0"
        assert "llm_provider" in data

    def test_health_response_format(self, client: TestClient) -> None:
        resp = client.get("/health")
        data = resp.json()
        assert isinstance(data["environment"], str)


class TestChatEndpoints:
    """チャットエンドポイントのテスト。"""

    def test_create_session(self, client: TestClient) -> None:
        resp = client.post("/api/v1/chat/sessions", json={
            "rag_enabled": False, "collection": "test",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert "session_id" in data
        assert data["rag_enabled"] is False
        assert data["collection"] == "test"

    def test_list_sessions_empty(self, client: TestClient) -> None:
        resp = client.get("/api/v1/chat/sessions")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0

    def test_list_sessions_after_create(self, client: TestClient) -> None:
        client.post("/api/v1/chat/sessions", json={})
        resp = client.get("/api/v1/chat/sessions")
        data = resp.json()
        assert data["total"] >= 1

    def test_get_session(self, client: TestClient) -> None:
        create_resp = client.post("/api/v1/chat/sessions", json={})
        session_id = create_resp.json()["session_id"]
        resp = client.get(f"/api/v1/chat/sessions/{session_id}")
        assert resp.status_code == 200
        assert resp.json()["session_id"] == session_id

    def test_get_nonexistent_session(self, client: TestClient) -> None:
        resp = client.get("/api/v1/chat/sessions/nonexistent")
        assert resp.status_code == 404

    def test_delete_session(self, client: TestClient) -> None:
        create_resp = client.post("/api/v1/chat/sessions", json={})
        session_id = create_resp.json()["session_id"]
        resp = client.delete(f"/api/v1/chat/sessions/{session_id}")
        assert resp.status_code == 204

    def test_delete_nonexistent_session(self, client: TestClient) -> None:
        resp = client.delete("/api/v1/chat/sessions/nonexistent")
        assert resp.status_code == 404


class TestDocumentEndpoints:
    """ドキュメントエンドポイントのテスト。"""

    def test_list_documents_empty(self, client: TestClient) -> None:
        resp = client.get("/api/v1/documents/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0

    def test_upload_unsupported_format(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.exe", b"binary", "application/octet-stream")},
        )
        assert resp.status_code == 400
