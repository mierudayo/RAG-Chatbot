"""ドキュメント管理ページ。"""

from __future__ import annotations

import httpx
import streamlit as st

API_BASE = st.secrets.get("api_url", "http://localhost:8000")


def main() -> None:
    """ドキュメント管理画面を描画する。"""
    st.set_page_config(page_title="ドキュメント管理", layout="wide")
    st.title("ドキュメント管理")

    # アップロード
    st.subheader("ドキュメントアップロード")
    col1, col2 = st.columns([3, 1])
    with col1:
        uploaded = st.file_uploader(
            "ファイルを選択", type=["txt", "md", "pdf", "csv", "json"],
        )
    with col2:
        collection = st.text_input("コレクション", value="default")

    if uploaded and st.button("アップロード"):
        with st.spinner("取り込み中..."):
            try:
                resp = httpx.post(
                    f"{API_BASE}/api/v1/documents/upload",
                    files={"file": (uploaded.name, uploaded.getvalue())},
                    params={"collection": collection},
                    timeout=120.0,
                )
                resp.raise_for_status()
                result = resp.json()
                st.success(f"完了: {result['chunk_count']}チャンクに分割")
            except httpx.HTTPError as e:
                st.error(f"失敗: {e}")

    # 一覧
    st.subheader("登録済みドキュメント")
    if st.button("一覧を更新"):
        try:
            resp = httpx.get(f"{API_BASE}/api/v1/documents/", timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
            if data["documents"]:
                for doc in data["documents"]:
                    with st.expander(f"{doc['filename']} ({doc['chunk_count']}チャンク)"):
                        st.write(f"ID: {doc['document_id']}")
                        st.write(f"作成日: {doc['created_at']}")
                        if st.button("削除", key=doc["document_id"]):
                            httpx.delete(
                                f"{API_BASE}/api/v1/documents/{doc['document_id']}",
                                timeout=10.0,
                            )
                            st.rerun()
            else:
                st.info("ドキュメントは登録されていません。")
        except httpx.HTTPError as e:
            st.error(f"取得に失敗しました: {e}")


if __name__ == "__main__":
    main()
