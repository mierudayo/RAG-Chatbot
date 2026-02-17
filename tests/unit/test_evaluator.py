"""評価エンジンのテスト。"""

from __future__ import annotations

import pytest

from src.evaluation.evaluator import EvalResult, EvalSample, RAGEvaluator
from src.evaluation.metrics import PipelineMetrics


class TestRAGEvaluator:
    """RAGEvaluatorのテスト。"""

    def setup_method(self) -> None:
        self.evaluator = RAGEvaluator(top_k=3)

    def test_evaluate_retrieval_perfect(self) -> None:
        """完全一致の検索品質を検証する。"""
        result = self.evaluator.evaluate_retrieval(
            retrieved_ids=["a", "b", "c"],
            relevant_ids={"a", "b", "c"},
        )
        assert result.precision == 1.0
        assert result.recall == 1.0
        assert result.mrr == 1.0

    def test_evaluate_retrieval_partial(self) -> None:
        """部分一致の検索品質を検証する。"""
        result = self.evaluator.evaluate_retrieval(
            retrieved_ids=["a", "x", "b"],
            relevant_ids={"a", "b", "c"},
        )
        assert 0.0 < result.precision < 1.0
        assert 0.0 < result.recall < 1.0

    def test_evaluate_generation_identical(self) -> None:
        """同一テキストの生成品質を検証する。"""
        result = self.evaluator.evaluate_generation(
            generated="hello world",
            reference="hello world",
        )
        assert result.rouge_l_f1 == 1.0

    def test_evaluate_generation_empty_reference(self) -> None:
        """正解なしの場合ゼロメトリクスを返す。"""
        result = self.evaluator.evaluate_generation("answer", "")
        assert result.rouge_l_f1 == 0.0

    def test_evaluate_sample(self) -> None:
        """サンプル評価のE2Eを検証する。"""
        sample = EvalSample(
            query="テスト", expected_answer="回答",
            relevant_chunk_ids=["c1", "c2"],
        )
        result = self.evaluator.evaluate_sample(
            sample=sample,
            generated_answer="回答テスト",
            retrieved_chunk_ids=["c1", "c3", "c4"],
            latency_ms=42.0,
            total_tokens=100,
        )
        assert isinstance(result, EvalResult)
        assert result.metrics.latency_ms == 42.0
        assert result.metrics.total_tokens == 100

    def test_aggregate_results(self) -> None:
        """結果集約を検証する。"""
        sample1 = EvalSample(query="q1", relevant_chunk_ids=["a"])
        sample2 = EvalSample(query="q2", relevant_chunk_ids=["b"])

        r1 = self.evaluator.evaluate_sample(
            sample1, "ans1", ["a", "x"], 10.0, 50,
        )
        r2 = self.evaluator.evaluate_sample(
            sample2, "ans2", ["b", "y"], 20.0, 80,
        )

        agg = self.evaluator.aggregate_results([r1, r2])
        assert isinstance(agg, PipelineMetrics)
        assert agg.latency_ms == 15.0
        assert agg.total_tokens == 130

    def test_aggregate_empty(self) -> None:
        """空リスト集約がゼロメトリクスを返す。"""
        agg = self.evaluator.aggregate_results([])
        assert agg.latency_ms == 0.0
