"""FastAPI依存性注入。

アプリケーションの各サービス・コンポーネントのファクトリ関数を提供し、
DIコンテナとして機能する。
"""

from __future__ import annotations

from functools import lru_cache

from src.core.config import AppSettings, VectorStoreType, get_settings
from src.rag.chunker import TextChunker
from src.rag.context_builder import ContextBuilder
from src.rag.pipeline import RAGPipeline
from src.rag.reranker import CrossEncoderReranker
from src.rag.retriever import VectorRetriever
from src.repositories.document_repository import InMemoryDocumentRepository
from src.services.chat_service import ChatService
from src.services.document_service import DocumentService
from src.services.embedding_service import EmbeddingService
from src.services.llm_service import LLMService
from src.vectorstore.base import BaseVectorStore
from src.vectorstore.chroma_store import ChromaVectorStore
from src.vectorstore.faiss_store import FAISSVectorStore


@lru_cache(maxsize=1)
def get_app_settings() -> AppSettings:
    """アプリケーション設定を取得する。"""
    return get_settings()


def _create_vector_store(settings: AppSettings) -> BaseVectorStore:
    """設定に基づいてベクトルストアを生成する。"""
    if settings.vector_store_type == VectorStoreType.CHROMA:
        return ChromaVectorStore(persist_directory=str(settings.chroma_persist_dir))
    return FAISSVectorStore(index_directory=str(settings.faiss_index_dir))


class ServiceContainer:
    """サービスコンテナ — シングルトンでサービスを管理する。"""

    _instance: ServiceContainer | None = None

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._llm_service: LLMService | None = None
        self._embedding_service: EmbeddingService | None = None
        self._chat_service: ChatService | None = None
        self._document_service: DocumentService | None = None
        self._vector_store: BaseVectorStore | None = None

    @classmethod
    def get_instance(cls) -> ServiceContainer:
        """コンテナのシングルトンを取得する。"""
        if cls._instance is None:
            settings = get_app_settings()
            cls._instance = cls(settings)
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """テスト用にコンテナをリセットする。"""
        cls._instance = None

    @property
    def settings(self) -> AppSettings:
        """設定を返す。"""
        return self._settings

    @property
    def vector_store(self) -> BaseVectorStore:
        """ベクトルストアを返す。"""
        if self._vector_store is None:
            self._vector_store = _create_vector_store(self._settings)
        return self._vector_store

    @property
    def embedding_service(self) -> EmbeddingService:
        """埋め込みサービスを返す。"""
        if self._embedding_service is None:
            self._embedding_service = EmbeddingService(self._settings)
        return self._embedding_service

    @property
    def llm_service(self) -> LLMService:
        """LLMサービスを返す。"""
        if self._llm_service is None:
            self._llm_service = LLMService(self._settings)
        return self._llm_service

    @property
    def document_service(self) -> DocumentService:
        """ドキュメントサービスを返す。"""
        if self._document_service is None:
            chunker = TextChunker(
                chunk_size=self._settings.rag_chunk_size,
                chunk_overlap=self._settings.rag_chunk_overlap,
            )
            doc_repo = InMemoryDocumentRepository()
            self._document_service = DocumentService(
                chunker=chunker,
                embedding_service=self.embedding_service,
                vector_store=self.vector_store,
                document_repository=doc_repo,
            )
        return self._document_service

    @property
    def chat_service(self) -> ChatService:
        """チャットサービスを返す。"""
        if self._chat_service is None:
            retriever = VectorRetriever(
                vector_store=self.vector_store,
                embedding_service=self.embedding_service,
                top_k=self._settings.rag_top_k,
            )
            reranker = (
                CrossEncoderReranker(top_n=self._settings.rag_rerank_top_n)
                if self._settings.rag_rerank_enabled
                else None
            )
            context_builder = ContextBuilder(
                max_tokens=self._settings.chat_max_tokens,
            )
            rag_pipeline = RAGPipeline(
                retriever=retriever,
                context_builder=context_builder,
                llm_service=self.llm_service,
                reranker=reranker,
            )
            self._chat_service = ChatService(
                llm_service=self.llm_service,
                rag_pipeline=rag_pipeline,
            )
        return self._chat_service


def get_container() -> ServiceContainer:
    """DIコンテナを取得する(FastAPI Depends用)。"""
    return ServiceContainer.get_instance()
