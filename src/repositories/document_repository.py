"""ドキュメントリポジトリ。

ドキュメントメタデータの永続化を管理する。
"""

from __future__ import annotations

from src.core.exceptions import DocumentNotFoundError
from src.core.logging import get_logger
from src.models.document import Document

logger = get_logger(__name__)


class DocumentRepository:
    """ドキュメントリポジトリ(インメモリ)。"""

    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}

    async def save(self, document: Document) -> None:
        self._documents[document.id] = document

    async def get(self, document_id: str) -> Document:
        if document_id not in self._documents:
            raise DocumentNotFoundError(document_id)
        return self._documents[document_id]

    async def list_all(self) -> list[Document]:
        return list(self._documents.values())

    async def delete(self, document_id: str) -> bool:
        if document_id in self._documents:
            del self._documents[document_id]
            return True
        return False

    async def count(self) -> int:
        return len(self._documents)

    async def exists(self, document_id: str) -> bool:
        return document_id in self._documents
