"""ベンチマークランナー。

評価データセットの読み込み、バッチ評価の実行、結果レポートの生成を行う。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from src.core.logging import get_logger
from src.evaluation.evaluator import EvalResult, EvalSample, RAGEvaluator
from src.evaluation.metrics import PipelineMetrics

logger = get_logger(__name__)


class BenchmarkRunner:
    """ベンチマーク実行エンジン。"""

    def __init__(self, evaluator: RAGEvaluator | None = None) -> None:
        self._evaluator = evaluator or RAGEvaluator()
        self._results: list[EvalResult] = []

    def load_samples(self, path: Path) -> list[EvalSample]:
        """JSONLファイルから評価サンプルを読み込む。

        各行は以下のJSON形式を期待する:
        {"query": "...", "expected_answer": "...", "relevant_chunk_ids": ["..."]}

        Args:
            path: JSONLファイルパス。

        Returns:
            EvalSampleのリスト。
        """
        samples: list[EvalSample] = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                samples.append(EvalSample(
                    query=data["query"],
                    expected_answer=data.get("expected_answer", ""),
                    relevant_chunk_ids=data.get("relevant_chunk_ids"),
                ))
        logger.info("評価サンプル読み込み完了", count=len(samples))
        return samples

    def add_result(self, result: EvalResult) -> None:
        """評価結果を追加する。"""
        self._results.append(result)

    def get_aggregate(self) -> PipelineMetrics:
        """集約メトリクスを取得する。"""
        return self._evaluator.aggregate_results(self._results)

    def export_report(self, output_path: Path) -> None:
        """評価結果をJSONファイルに出力する。

        Args:
            output_path: 出力先パス。
        """
        aggregate = self.get_aggregate()
        report = {
            "summary": asdict(aggregate),
            "sample_count": len(self._results),
            "details": [
                {
                    "query": r.query,
                    "generated_answer": r.generated_answer[:200],
                    "metrics": asdict(r.metrics),
                    "retrieved_chunks": len(r.retrieved_chunk_ids),
                }
                for r in self._results
            ],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        logger.info("評価レポート出力", path=str(output_path))

    def reset(self) -> None:
        """結果をクリアする。"""
        self._results.clear()
