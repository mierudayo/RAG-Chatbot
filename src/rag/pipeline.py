"""RAGパイプライン。

クエリ → 埋め込み → 検索 → リランク → コンテキスト構築 → LLM応答
の一連のフローをオーケストレーションする。
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from src.core.logging import get_logger
from src.llm.base import BaseLLMClient, LLMResponse
from src.llm.prompt_templates import PromptTemplateManager
from src.models.chat import ChatMessage, ChatSession, MessageRole
from src.models.document import SearchResult
from src.rag.context_builder import ContextBuilder
from src.rag.reranker import CrossEncoderReranker
from src.rag.retriever import VectorRetriever

logger = get_logger(__name__)


class RAGPipeline:
    """Retrieval-Augmented Generation パイプライン。

    Args:
        llm_client: LLMクライアント。
        retriever: ベクトル検索リトリーバー。
        embedding_fn: テキスト→埋め込みの非同期関数。
        reranker: リランカー(Noneで無効)。
        context_builder: コンテキストビルダー。
        template_manager: プロンプトテンプレートマネージャー。
    """

    def __init__(
        self,
        llm_client: BaseLLMClient,
        retriever: VectorRetriever,
        embedding_fn,
        reranker: CrossEncoderReranker | None = None,
        context_builder: ContextBuilder | None = None,
        template_manager: PromptTemplateManager | None = None,
    ) -> None:
        self._llm = llm_client
        self._retriever = retriever
        self._embed = embedding_fn
        self._reranker = reranker
        self._context_builder = context_builder or ContextBuilder()
        self._templates = template_manager or PromptTemplateManager()

    async def query(
        self,
        question: str,
        session: ChatSession | None = None,
        *,
        collection: str = "default",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> tuple[LLMResponse, list[SearchResult]]:
        """RAG付きでクエリに回答する。

        Args:
            question: ユーザーの質問。
            session: 会話セッション(履歴参照用)。
            collection: 検索対象コレクション。
            temperature: LLMサンプリング温度。
            max_tokens: 最大生成トークン数。

        Returns:
            (LLMレスポンス, 使用された検索結果) のタプル。
        """
        logger.info("RAGクエリ開始", question=question[:50])

        # 1. クエリを埋め込みベクトルに変換
        query_embedding = await self._embed(question)

        # 2. ベクトル検索
        results = await self._retriever.retrieve(
            query_embedding, collection=collection,
        )

        # 3. リランク
        if self._reranker and results:
            results = await self._reranker.rerank(question, results)

        # 4. コンテキスト構築
        context = self._context_builder.build(results)

        # 5. プロンプト構築
        if session and session.messages:
            history = self._format_history(session)
            prompt = self._templates.get("rag_qa_with_history").format(
                context=context, history=history, question=question,
            )
        else:
            prompt = self._templates.get("rag_qa").format(
                context=context, question=question,
            )

        # 6. LLM応答生成
        messages = [
            ChatMessage(
                role=MessageRole.SYSTEM,
                content=self._templates.get("system_default").template,
            ),
            ChatMessage(role=MessageRole.USER, content=prompt),
        ]
        response = await self._llm.generate(
            messages, temperature=temperature, max_tokens=max_tokens,
        )

        logger.info(
            "RAGクエリ完了",
            sources=len(results),
            tokens=response.total_tokens,
        )
        return response, results

    async def stream_query(
        self,
        question: str,
        session: ChatSession | None = None,
        *,
        collection: str = "default",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """RAG付きクエリにストリーミングで回答する。"""
        query_embedding = await self._embed(question)
        results = await self._retriever.retrieve(query_embedding, collection=collection)

        if self._reranker and results:
            results = await self._reranker.rerank(question, results)

        context = self._context_builder.build(results)
        prompt = self._templates.get("rag_qa").format(context=context, question=question)

        messages = [
            ChatMessage(
                role=MessageRole.SYSTEM,
                content=self._templates.get("system_default").template,
            ),
            ChatMessage(role=MessageRole.USER, content=prompt),
        ]

        async for chunk in self._llm.stream(
            messages, temperature=temperature, max_tokens=max_tokens,
        ):
            yield chunk

    def _format_history(self, session: ChatSession, limit: int = 10) -> str:
        """会話履歴を文字列にフォーマットする。"""
        recent = session.get_recent_messages(limit)
        lines: list[str] = []
        for msg in recent:
            role_label = {"user": "ユーザー", "assistant": "AI", "system": "システム"}
            label = role_label.get(msg.role.value, msg.role.value)
            lines.append(f"{label}: {msg.content}")
        return "\n".join(lines)
