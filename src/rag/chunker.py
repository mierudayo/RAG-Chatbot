"""テキストチャンキング。

ドキュメントを適切なサイズのチャンクに分割する。
再帰的分割、文単位分割、トークンベース分割の戦略を提供する。
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import ClassVar

from src.core.logging import get_logger
from src.models.document import Document, DocumentChunk

logger = get_logger(__name__)


class ChunkStrategy(StrEnum):
    """チャンキング戦略。"""

    RECURSIVE = "recursive"
    SENTENCE = "sentence"
    FIXED = "fixed"


class TextChunker:
    """テキストチャンカー。

    Args:
        chunk_size: チャンクの最大文字数。
        chunk_overlap: チャンク間の重複文字数。
        strategy: チャンキング戦略。
    """

    # 再帰的分割で使用するセパレータ(優先度順)
    SEPARATORS: ClassVar[list[str]] = [
        "\n\n", "\n", "。", ".", "！", "!", "？", "?", "、", ",", " ", "",
    ]

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        strategy: ChunkStrategy = ChunkStrategy.RECURSIVE,
    ) -> None:
        if chunk_overlap >= chunk_size:
            chunk_overlap = chunk_size // 4
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._strategy = strategy

    def chunk_document(self, document: Document) -> list[DocumentChunk]:
        """ドキュメントをチャンクに分割する。

        Args:
            document: 分割対象のドキュメント。

        Returns:
            DocumentChunkのリスト。
        """
        if not document.content.strip():
            return []

        if self._strategy == ChunkStrategy.RECURSIVE:
            texts = self._recursive_split(document.content)
        elif self._strategy == ChunkStrategy.SENTENCE:
            texts = self._sentence_split(document.content)
        else:
            texts = self._fixed_split(document.content)

        chunks: list[DocumentChunk] = []
        offset = 0
        for i, text in enumerate(texts):
            start = document.content.find(text, offset)
            if start == -1:
                start = offset
            chunks.append(DocumentChunk(
                document_id=document.id,
                content=text,
                chunk_index=i,
                start_char=start,
                end_char=start + len(text),
                metadata=document.metadata,
            ))
            offset = start + len(text) - self._chunk_overlap

        logger.info(
            "チャンキング完了",
            doc_id=document.id,
            chunks=len(chunks),
            strategy=self._strategy.value,
        )
        return chunks

    def _recursive_split(self, text: str) -> list[str]:
        """再帰的にテキストを分割する。"""
        if len(text) <= self._chunk_size:
            return [text.strip()] if text.strip() else []

        for sep in self.SEPARATORS:
            if sep and sep in text:
                parts = text.split(sep)
                return self._merge_splits(parts, sep)

        return self._fixed_split(text)

    def _merge_splits(self, parts: list[str], separator: str) -> list[str]:
        """分割された部分を指定サイズにマージする。"""
        merged: list[str] = []
        current: list[str] = []
        current_len = 0

        for part in parts:
            part_len = len(part) + len(separator)
            if current_len + part_len > self._chunk_size and current:
                merged.append(separator.join(current).strip())
                # オーバーラップ処理
                while current and current_len > self._chunk_overlap:
                    removed = current.pop(0)
                    current_len -= len(removed) + len(separator)
            current.append(part)
            current_len += part_len

        if current:
            text = separator.join(current).strip()
            if text:
                merged.append(text)

        return merged

    def _sentence_split(self, text: str) -> list[str]:
        """文単位で分割する。"""
        sentences = re.split(r"(?<=[。！？.!?])\s*", text)
        return self._merge_splits(sentences, "")

    def _fixed_split(self, text: str) -> list[str]:
        """固定長で分割する。"""
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + self._chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += self._chunk_size - self._chunk_overlap
        return chunks
