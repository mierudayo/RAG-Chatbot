"""評価APIルーター。

RAGパイプラインの品質評価エンドポイントを提供する。
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends

from src.api.dependencies import ServiceContainer, get_container
from src.api.schemas import (
    EvaluationMetrics,
    EvaluationRequest,
    EvaluationResponse,
)

router = APIRouter(prefix="/evaluation", tags=["評価"])


@router.post(
    "/run",
    response_model=EvaluationResponse,
)
async def run_evaluation(
    body: EvaluationRequest,
    container: ServiceContainer = Depends(get_container),
) -> EvaluationResponse:
    """単一クエリに対してRAG評価を実行する。"""
    start = time.perf_counter()

    session = container.chat_service.create_session(
        rag_enabled=True, collection=body.collection,
    )
    msg, sources = await container.chat_service.send_message(
        session.id, body.query,
    )

    latency = (time.perf_counter() - start) * 1000

    metrics = EvaluationMetrics(
        retrieval_precision=None,
        retrieval_recall=None,
        answer_relevance=None,
        faithfulness=None,
        rouge_l=None,
        latency_ms=round(latency, 2),
    )

    container.chat_service.delete_session(session.id)

    return EvaluationResponse(
        query=body.query,
        answer=msg.content,
        metrics=metrics,
        sources_used=len(sources),
    )
