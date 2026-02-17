"""ベンチマークランナーのテスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.benchmark import BenchmarkRunner
from src.evaluation.evaluator import EvalResult, EvalSample, RAGEvaluator
from src.evaluation.metrics import (
    GenerationMetrics,
    PipelineMetrics,
    RetrievalMetrics,
)


class TestBenchmarkRunner:
    """BenchmarkRunnerのテスト。"""

    def setup_method(self) -> None:
        self.runner = BenchmarkRunner()

    def test_load_samples(self, tmp_path: Path) -> None:
        """JSONLファイルの読み込みを検証する。"""
        data = tmp_path / "test.jsonl"
        data.write_text(
            json.dumps({"query": "q1", "expected_answer": "a1"}) + "\n"
            + json.dumps({"query": "q2", "relevant_chunk_ids": ["c1"]}) + "\n"
        )
        samples = self.runner.load_samples(data)
        assert len(samples) == 2
        assert samples[0].expected_answer == "a1"
        assert samples[1].relevant_chunk_ids == ["c1"]

    def test_add_result_and_aggregate(self) -> None:
        """結果追加と集約を検証する。"""
        result = EvalResult(
            query="test",
            generated_answer="answer",
            metrics=PipelineMetrics(latency_ms=10.0, total_tokens=50),
            retrieved_chunk_ids=["c1"],
        )
        self.runner.add_result(result)
        agg = self.runner.get_aggregate()
        assert agg.latency_ms == 10.0

    def test_export_report(self, tmp_path: Path) -> None:
        """レポート出力を検証する。"""
        result = EvalResult(
            query="test",
            generated_answer="answer",
            metrics=PipelineMetrics(latency_ms=5.0),
            retrieved_chunk_ids=[],
        )
        self.runner.add_result(result)
        output = tmp_path / "report.json"
        self.runner.export_report(output)
        assert output.exists()
        report = json.loads(output.read_text())
        assert report["sample_count"] == 1
        assert "summary" in report

    def test_reset(self) -> None:
        """クリアを検証する。"""
        result = EvalResult(
            query="test", generated_answer="a",
            metrics=PipelineMetrics(), retrieved_chunk_ids=[],
        )
        self.runner.add_result(result)
        self.runner.reset()
        agg = self.runner.get_aggregate()
        assert agg.latency_ms == 0.0
