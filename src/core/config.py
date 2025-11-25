"""アプリケーション設定。

pydantic-settingsを用いて環境変数から設定を読み込む。
.envファイルの自動読み込みにも対応する。
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    """実行環境。"""

    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class LLMProvider(str, Enum):
    """LLMプロバイダー種別。"""

    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"
    OPENAI_COMPATIBLE = "openai_compatible"


class VectorStoreType(str, Enum):
    """ベクトルストア種別。"""

    CHROMA = "chroma"
    FAISS = "faiss"


class AppSettings(BaseSettings):
    """アプリケーション全体の設定。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # -- アプリケーション ------------------------------------------------
    app_env: Environment = Environment.DEVELOPMENT
    app_debug: bool = True
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # -- LLM プロバイダー ------------------------------------------------
    llm_provider: LLMProvider = LLMProvider.OLLAMA

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # HuggingFace
    hf_model_name: str = "microsoft/DialoGPT-medium"
    hf_device: str = "cpu"
    hf_token: str = ""

    # OpenAI互換
    openai_compatible_base_url: str = "http://localhost:8080/v1"
    openai_compatible_api_key: str = "dummy"
    openai_compatible_model: str = "local-model"

    # -- 埋め込みモデル --------------------------------------------------
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"

    # -- ベクトルストア --------------------------------------------------
    vector_store_type: VectorStoreType = VectorStoreType.CHROMA
    chroma_persist_dir: Path = Path("./chroma_data")
    faiss_index_dir: Path = Path("./faiss_index")

    # -- RAG パイプライン ------------------------------------------------
    rag_chunk_size: int = Field(default=512, ge=64, le=4096)
    rag_chunk_overlap: int = Field(default=64, ge=0, le=512)
    rag_top_k: int = Field(default=5, ge=1, le=50)
    rag_rerank_enabled: bool = True
    rag_rerank_top_n: int = Field(default=3, ge=1, le=20)

    # -- チャット --------------------------------------------------------
    chat_max_history: int = Field(default=20, ge=1, le=100)
    chat_max_tokens: int = Field(default=2048, ge=64, le=32768)
    chat_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    chat_system_prompt: str = "あなたは親切で知識豊富なAIアシスタントです。"

    # -- レートリミット --------------------------------------------------
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60

    # -- Streamlit UI ---------------------------------------------------
    streamlit_api_url: str = "http://localhost:8000"

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """ログレベルの正当性を検証する。"""
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            msg = f"ログレベルは {allowed} のいずれかを指定してください"
            raise ValueError(msg)
        return upper

    @property
    def is_development(self) -> bool:
        """開発環境かどうかを返す。"""
        return self.app_env == Environment.DEVELOPMENT


def get_settings() -> AppSettings:
    """設定のシングルトンインスタンスを取得する。"""
    return AppSettings()
