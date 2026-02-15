"""評価ダッシュボードページ。

RAGパイプラインの品質メトリクスを可視化する。
"""

from __future__ import annotations

import httpx
import streamlit as st

API_BASE = st.secrets.get("api_url", "http://localhost:8000")


def main() -> None:
    """評価ダッシュボードを描画する。"""
    st.set_page_config(page_title="評価ダッシュボード", layout="wide")
    st.title("RAG 評価ダッシュボード")

    with st.form("eval_form"):
        query = st.text_area("評価クエリ", height=100)
        expected = st.text_area("期待される回答(オプション)", height=100)
        collection = st.text_input("コレクション", value="default")
        submitted = st.form_submit_button("評価実行")

    if submitted and query:
        with st.spinner("評価中..."):
            try:
                resp = httpx.post(
                    f"{API_BASE}/api/v1/evaluation/run",
                    json={
                        "query": query,
                        "expected_answer": expected or None,
                        "collection": collection,
                    },
                    timeout=120.0,
                )
                resp.raise_for_status()
                result = resp.json()
            except httpx.HTTPError as e:
                st.error(f"評価に失敗しました: {e}")
                return

        st.subheader("生成された回答")
        st.write(result["answer"])

        st.subheader("メトリクス")
        metrics = result["metrics"]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("レイテンシ", f"{metrics['latency_ms']:.1f}ms")
        with col2:
            st.metric("使用ソース数", result["sources_used"])
        with col3:
            if metrics.get("rouge_l") is not None:
                st.metric("ROUGE-L", f"{metrics['rouge_l']:.3f}")


if __name__ == "__main__":
    main()
