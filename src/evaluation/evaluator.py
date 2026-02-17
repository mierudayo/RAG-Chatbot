"""RAGパイプラインの評価エンジン。

クエリセットに対してRAGパイプラインを実行し、各種メトリクスを集約する。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from src.core.logging import get_logger
from src.evaluation.metrics import (
    GenerationMetrics,
    PipelineMetrics,
    RetrievalMetrics,
    compute_f1,
    compute_mrr,
    compute_ndcg,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_rouge_l,
)

logger = get_logger(__name__)


@dataclass
class EvalSample:
    """評価用サンプルデータ。"""

    query: str
    expected_answer: str = ""
    relevant_chunk_ids: list[str] | None = None


@dataclass
class EvalResult:
    """単一クエリの評価結果。"""

    query: str
    generated_answer: str
    metrics: PipelineMetrics
    retrieved_chunk_ids: list[str]


class RAGEvaluator:
    """RAGパイプライン評価エンジン。

    評価サンプル群に対してパイプラインを走らせ、
    Retrieval/Generationの品質を計測・集約する。
    """

    def __init__(self, top_k: int = 5) -> None:
        self._top_k = top_k

    def evaluate_retrieval(
        self,
        retrieved_ids: list[str],
        relevant_ids: set[str],
    ) -> RetrievalMetrics:
        """検索品質を評価する。"""
        precision = compute_precision_at_k(retrieved_ids, relevant_ids, self._top_k)
        recall = compute_recall_at_k(retrieved_ids, relevant_ids, self._top_k)
        f1 = compute_f1(precision, recall)
        mrr = compute_mrr(retrieved_ids, relevant_ids)
        ndcg = compute_ndcg(retrieved_ids, relevant_ids, self._top_k)

        return RetrievalMetrics(
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            mrr=round(mrr, 4),
            ndcg=round(ndcg, 4),
        )

    def evaluate_generation(
        self,
        generated: str,
        reference: str,
    ) -> GenerationMetrics:
        """生成品質を評価する。"""
        if not reference:
            return GenerationMetrics()

        p, r, f1 = compute_rouge_l(generated, reference)
        return GenerationMetrics(
            rouge_l_precision=round(p, 4),
            rouge_l_recall=round(r, 4),
            rouge_l_f1=round(f1, 4),
        )

    def evaluate_sample(
        self,
        sample: EvalSample,
        generated_answer: str,
        retrieved_chunk_ids: list[str],
        latency_ms: float,
        total_tokens: int = 0,
    ) -> EvalResult:
        """1件の評価サンプルを処理する。"""
        relevant_ids = set(sample.relevant_chunk_ids or [])
        retrieval = self.evaluate_retrieval(retrieved_chunk_ids, relevant_ids)
        generation = self.evaluate_generation(generated_answer, sample.expected_answer)

        metrics = PipelineMetrics(
            retrieval=retrieval,
            generation=generation,
            latency_ms=round(latency_ms, 2),
            total_tokens=total_tokens,
        )

        return EvalResult(
            query=sample.query,
            generated_answer=generated_answer,
            metrics=metrics,
            retrieved_chunk_ids=retrieved_chunk_ids,
        )

    def aggregate_results(self, results: list[EvalResult]) -> PipelineMetrics:
        """複数の評価結果を集約する。

        各メトリクスの平均を計算する。

        Args:
            results: 個別評価結果のリスト。

        Returns:
            集約されたPipelineMetrics。
        """
        if not results:
            return PipelineMetrics()

        n = len(results)

        avg_retrieval = RetrievalMetrics(
            precision=round(sum(r.metrics.retrieval.precision for r in results) / n, 4),
            recall=round(sum(r.metrics.retrieval.recall for r in results) / n, 4),
            f1=round(sum(r.metrics.retrieval.f1 for r in results) / n, 4),
            mrr=round(sum(r.metrics.retrieval.mrr for r in results) / n, 4),
            ndcg=round(sum(r.metrics.retrieval.ndcg for r in results) / n, 4),
        )

        avg_generation = GenerationMetrics(
            rouge_l_precision=round(
                sum(r.metrics.generation.rouge_l_precision for r in results) / n, 4,
            ),
            rouge_l_recall=round(
                sum(r.metrics.generation.rouge_l_recall for r in results) / n, 4,
            ),
            rouge_l_f1=round(
                sum(r.metrics.generation.rouge_l_f1 for r in results) / n, 4,
            ),
        )

        avg_latency = round(sum(r.metrics.latency_ms for r in results) / n, 2)
        total_tokens = sum(r.metrics.total_tokens for r in results)

        return PipelineMetrics(
            retrieval=avg_retrieval,
            generation=avg_generation,
            latency_ms=avg_latency,
            total_tokens=total_tokens,
        )
