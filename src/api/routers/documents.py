"""ドキュメントAPIルーター。

ドキュメントのアップロード・一覧・削除のエンドポイントを提供する。
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, UploadFile

from src.api.dependencies import ServiceContainer, get_container
from src.api.schemas import (
    DocumentListResponse,
    ErrorResponse,
    UploadDocumentResponse,
)
from src.core.exceptions import DocumentNotFoundError

router = APIRouter(prefix="/documents", tags=["ドキュメント"])


@router.post(
    "/upload",
    response_model=UploadDocumentResponse,
    status_code=201,
    responses={400: {"model": ErrorResponse}},
)
async def upload_document(
    file: UploadFile,
    collection: str = "default",
    container: ServiceContainer = Depends(get_container),
) -> UploadDocumentResponse:
    """ドキュメントをアップロードしてRAGに取り込む。

    対応形式: .txt, .md, .pdf (テキスト抽出)。
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="ファイル名が必要です")

    allowed_exts = {".txt", ".md", ".pdf", ".csv", ".json"}
    ext = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"非対応のファイル形式: {ext} (対応: {allowed_exts})",
        )

    content_bytes = await file.read()
    content = content_bytes.decode("utf-8", errors="replace")

    doc = await container.document_service.ingest_document(
        content=content,
        collection=collection,
    )

    return UploadDocumentResponse(
        document_id=doc.id,
        filename=file.filename,
        chunk_count=doc.char_count,
    )


@router.get(
    "/",
    response_model=DocumentListResponse,
)
async def list_documents(
    collection: str = "default",
    container: ServiceContainer = Depends(get_container),
) -> DocumentListResponse:
    """取り込み済みドキュメント一覧を返す。"""
    stats = await container.document_service.get_collection_stats(collection)
    return DocumentListResponse(documents=[], total=stats.get("total_chunks", 0))


@router.delete(
    "/{document_id}",
    status_code=204,
    responses={404: {"model": ErrorResponse}},
)
async def delete_document(
    document_id: str,
    container: ServiceContainer = Depends(get_container),
) -> None:
    """ドキュメントを削除する。"""
    try:
        await container.document_service.delete_document(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=exc.message) from exc
