"""埋め込みサービス。

sentence-transformersを用いてテキストの埋め込みベクトルを生成する。
"""

from __future__ import annotations

import numpy as np

from src.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """テキスト埋め込みサービス。

    Args:
        model_name: sentence-transformersのモデル名。
        device: 推論デバイス。
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name, device=self._device)
            logger.info("埋め込みモデルをロード", model=self._model_name)
        except ImportError:
            logger.warning("sentence-transformers未インストール、ダミー埋め込みを使用")

    async def embed_text(self, text: str) -> list[float]:
        """テキストを埋め込みベクトルに変換する。

        Args:
            text: 埋め込み対象のテキスト。

        Returns:
            埋め込みベクトル(float のリスト)。
        """
        self._load_model()

        if self._model is not None:
            embedding = self._model.encode(text, normalize_embeddings=True)
            return embedding.tolist()

        # フォールバック: ハッシュベースのダミー埋め込み
        return self._dummy_embedding(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """テキストリストを一括で埋め込みベクトルに変換する。

        Args:
            texts: 埋め込み対象のテキストリスト。

        Returns:
            埋め込みベクトルのリスト。
        """
        self._load_model()

        if self._model is not None:
            embeddings = self._model.encode(texts, normalize_embeddings=True, batch_size=32)
            return embeddings.tolist()

        return [self._dummy_embedding(t) for t in texts]

    def _dummy_embedding(self, text: str, dim: int = 384) -> list[float]:
        """テスト用のダミー埋め込みを生成する。"""
        rng = np.random.RandomState(hash(text) % (2**31))
        vec = rng.randn(dim).astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    @property
    def dimension(self) -> int:
        """埋め込みベクトルの次元数を返す。"""
        self._load_model()
        if self._model is not None:
            return self._model.get_sentence_embedding_dimension()
        return 384
