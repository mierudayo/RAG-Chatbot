"""Streamlit チャットボットUI。

ブラウザベースのチャットインターフェースを提供する。
FastAPIバックエンドのREST APIと通信してチャット機能を実現する。
"""

from __future__ import annotations

import httpx
import streamlit as st

API_BASE = st.secrets.get("api_url", "http://localhost:8000")


def init_session_state() -> None:
    """Streamlitセッションステートを初期化する。"""
    if "session_id" not in st.session_state:
        st.session_state.session_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag_enabled" not in st.session_state:
        st.session_state.rag_enabled = True


def create_chat_session(rag_enabled: bool = True, collection: str = "default") -> str | None:
    """バックエンドにセッション作成リクエストを送信する。"""
    try:
        resp = httpx.post(
            f"{API_BASE}/api/v1/chat/sessions",
            json={"rag_enabled": rag_enabled, "collection": collection},
            timeout=10.0,
        )
        resp.raise_for_status()
        return resp.json()["session_id"]
    except httpx.HTTPError as e:
        st.error(f"セッション作成に失敗しました: {e}")
        return None


def send_message(session_id: str, content: str) -> dict | None:
    """メッセージを送信して応答を取得する。"""
    try:
        resp = httpx.post(
            f"{API_BASE}/api/v1/chat/sessions/{session_id}/messages",
            json={"content": content, "stream": False},
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError as e:
        st.error(f"メッセージ送信に失敗しました: {e}")
        return None


def upload_document(file_bytes: bytes, filename: str, collection: str = "default") -> dict | None:
    """ドキュメントをアップロードする。"""
    try:
        resp = httpx.post(
            f"{API_BASE}/api/v1/documents/upload",
            files={"file": (filename, file_bytes)},
            params={"collection": collection},
            timeout=120.0,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError as e:
        st.error(f"アップロードに失敗しました: {e}")
        return None


def render_sidebar() -> None:
    """サイドバーを描画する。"""
    with st.sidebar:
        st.header("設定")

        st.session_state.rag_enabled = st.checkbox(
            "RAGを有効にする", value=st.session_state.rag_enabled,
        )

        collection = st.text_input("コレクション名", value="default")

        if st.button("新しいセッション"):
            session_id = create_chat_session(
                rag_enabled=st.session_state.rag_enabled,
                collection=collection,
            )
            if session_id:
                st.session_state.session_id = session_id
                st.session_state.messages = []
                st.success(f"セッション作成: {session_id[:8]}...")

        st.divider()
        st.header("ドキュメント")

        uploaded_file = st.file_uploader(
            "ドキュメントをアップロード",
            type=["txt", "md", "pdf", "csv", "json"],
        )
        if uploaded_file and st.button("取り込み"):
            result = upload_document(
                uploaded_file.getvalue(),
                uploaded_file.name,
                collection,
            )
            if result:
                st.success(
                    f"取り込み完了: {result['chunk_count']}チャンク"
                )


def render_chat() -> None:
    """チャット画面を描画する。"""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"ソース ({len(msg['sources'])}件)"):
                    for src in msg["sources"]:
                        st.caption(f"[{src['chunk_id'][:8]}] スコア: {src['score']:.3f}")
                        st.text(src["content"][:200])

    if prompt := st.chat_input("メッセージを入力..."):
        if not st.session_state.session_id:
            session_id = create_chat_session(
                rag_enabled=st.session_state.rag_enabled,
            )
            if not session_id:
                return
            st.session_state.session_id = session_id

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("考え中..."):
                response = send_message(st.session_state.session_id, prompt)

            if response:
                st.markdown(response["content"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response["content"],
                    "sources": response.get("sources", []),
                })


def main() -> None:
    """Streamlitアプリケーションのエントリーポイント。"""
    st.set_page_config(
        page_title="LLM RAG チャットボット",
        page_icon="🤖",
        layout="wide",
    )
    st.title("LLM RAG チャットボット")
    st.caption("ドキュメントベースのインテリジェントチャットアシスタント")

    init_session_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
