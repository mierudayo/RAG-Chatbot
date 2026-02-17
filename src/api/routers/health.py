"""ヘルスチェックルーター。"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import ServiceContainer, get_container
from src.api.schemas import HealthResponse

router = APIRouter(tags=["ヘルスチェック"])


@router.get("/health", response_model=HealthResponse)
async def health(
    container: ServiceContainer = Depends(get_container),
) -> HealthResponse:
    """アプリケーションのヘルスチェック。"""
    s = container.settings
    return HealthResponse(
        status="ok",
        version="1.0.0",
        llm_provider=s.llm_provider.value,
        vector_store=s.vector_store_type.value,
        environment=s.app_env.value,
    )
