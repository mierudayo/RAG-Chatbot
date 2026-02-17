"""評価メトリクスのテスト。"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    compute_f1,
    compute_mrr,
    compute_ndcg,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_rouge_l,
    cosine_similarity,
)


class TestPrecisionAtK:
    """Precision@Kのテスト。"""

    def test_perfect_precision(self) -> None:
        assert compute_precision_at_k(["a", "b"], {"a", "b"}) == 1.0

    def test_half_precision(self) -> None:
        assert compute_precision_at_k(["a", "b", "c", "d"], {"a", "c"}) == 0.5

    def test_zero_precision(self) -> None:
        assert compute_precision_at_k(["x", "y"], {"a", "b"}) == 0.0

    def test_empty_retrieved(self) -> None:
        assert compute_precision_at_k([], {"a"}) == 0.0

    def test_at_k(self) -> None:
        result = compute_precision_at_k(["a", "x", "b"], {"a", "b"}, k=2)
        assert result == 0.5


class TestRecallAtK:
    """Recall@Kのテスト。"""

    def test_perfect_recall(self) -> None:
        assert compute_recall_at_k(["a", "b"], {"a", "b"}) == 1.0

    def test_partial_recall(self) -> None:
        assert compute_recall_at_k(["a", "x"], {"a", "b"}) == 0.5

    def test_empty_relevant(self) -> None:
        assert compute_recall_at_k(["a"], set()) == 0.0


class TestF1:
    """F1スコアのテスト。"""

    def test_perfect(self) -> None:
        assert compute_f1(1.0, 1.0) == 1.0

    def test_zero(self) -> None:
        assert compute_f1(0.0, 0.0) == 0.0

    def test_balanced(self) -> None:
        result = compute_f1(0.5, 0.5)
        assert abs(result - 0.5) < 1e-6


class TestMRR:
    """MRRのテスト。"""

    def test_first_position(self) -> None:
        assert compute_mrr(["a", "b", "c"], {"a"}) == 1.0

    def test_second_position(self) -> None:
        assert compute_mrr(["x", "a", "b"], {"a"}) == 0.5

    def test_not_found(self) -> None:
        assert compute_mrr(["x", "y", "z"], {"a"}) == 0.0


class TestNDCG:
    """nDCGのテスト。"""

    def test_perfect_ranking(self) -> None:
        result = compute_ndcg(["a", "b"], {"a", "b"}, k=2)
        assert abs(result - 1.0) < 1e-6

    def test_empty(self) -> None:
        assert compute_ndcg([], {"a"}) == 0.0

    def test_partial(self) -> None:
        result = compute_ndcg(["x", "a"], {"a"}, k=2)
        assert 0.0 < result < 1.0


class TestRougeL:
    """ROUGE-Lのテスト。"""

    def test_identical(self) -> None:
        p, r, f1 = compute_rouge_l("hello world", "hello world")
        assert abs(f1 - 1.0) < 1e-6

    def test_no_overlap(self) -> None:
        p, r, f1 = compute_rouge_l("hello world", "foo bar")
        assert f1 == 0.0

    def test_partial_overlap(self) -> None:
        p, r, f1 = compute_rouge_l("the cat sat on the mat", "the cat on the mat")
        assert 0.0 < f1 < 1.0

    def test_empty_prediction(self) -> None:
        p, r, f1 = compute_rouge_l("", "hello")
        assert f1 == 0.0


class TestCosineSimilarity:
    """コサイン類似度のテスト。"""

    def test_identical_vectors(self) -> None:
        v = np.array([1.0, 2.0, 3.0])
        assert abs(cosine_similarity(v, v) - 1.0) < 1e-6

    def test_orthogonal_vectors(self) -> None:
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert abs(cosine_similarity(a, b)) < 1e-6

    def test_opposite_vectors(self) -> None:
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert abs(cosine_similarity(a, b) - (-1.0)) < 1e-6

    def test_zero_vector(self) -> None:
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 2.0])
        assert cosine_similarity(a, b) == 0.0
