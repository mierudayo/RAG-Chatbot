"""検索・生成品質の評価メトリクス。

RAGパイプラインの品質を定量評価するためのメトリクスコレクションを提供する。
Retrieval品質(Precision, Recall, MRR)とGeneration品質(ROUGE-L,
Faithfulness, Answer Relevance)を計算する。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class RetrievalMetrics:
    """検索品質メトリクス。"""

    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    mrr: float = 0.0
    ndcg: float = 0.0


@dataclass
class GenerationMetrics:
    """生成品質メトリクス。"""

    rouge_l_precision: float = 0.0
    rouge_l_recall: float = 0.0
    rouge_l_f1: float = 0.0
    answer_relevance: float = 0.0
    faithfulness: float = 0.0


@dataclass
class PipelineMetrics:
    """パイプライン全体の評価メトリクス。"""

    retrieval: RetrievalMetrics = field(default_factory=RetrievalMetrics)
    generation: GenerationMetrics = field(default_factory=GenerationMetrics)
    latency_ms: float = 0.0
    total_tokens: int = 0


def compute_precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int | None = None,
) -> float:
    """Precision@Kを計算する。

    Args:
        retrieved_ids: 検索結果のID順序付きリスト。
        relevant_ids: 正解(関連)ドキュメントIDの集合。
        k: 上位K件(Noneの場合は全件)。

    Returns:
        Precision@K値(0.0〜1.0)。
    """
    if not retrieved_ids:
        return 0.0
    top_k = retrieved_ids[:k] if k else retrieved_ids
    relevant_count = sum(1 for rid in top_k if rid in relevant_ids)
    return relevant_count / len(top_k)


def compute_recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int | None = None,
) -> float:
    """Recall@Kを計算する。

    Args:
        retrieved_ids: 検索結果のID順序付きリスト。
        relevant_ids: 正解ドキュメントIDの集合。
        k: 上位K件。

    Returns:
        Recall@K値(0.0〜1.0)。
    """
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k] if k else retrieved_ids
    relevant_count = sum(1 for rid in top_k if rid in relevant_ids)
    return relevant_count / len(relevant_ids)


def compute_f1(precision: float, recall: float) -> float:
    """F1スコアを計算する。"""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_mrr(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    """Mean Reciprocal Rank(MRR)を計算する。

    最初の関連ドキュメントの逆順位を返す。

    Args:
        retrieved_ids: 検索結果のID順序付きリスト。
        relevant_ids: 正解ドキュメントIDの集合。

    Returns:
        MRR値(0.0〜1.0)。
    """
    for i, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / i
    return 0.0


def compute_ndcg(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int | None = None,
) -> float:
    """Normalized Discounted Cumulative Gain(nDCG)を計算する。

    バイナリ関連度(関連=1, 非関連=0)で計算する。

    Args:
        retrieved_ids: 検索結果のID順序付きリスト。
        relevant_ids: 正解ドキュメントIDの集合。
        k: 上位K件。

    Returns:
        nDCG@K値(0.0〜1.0)。
    """
    top_k = retrieved_ids[:k] if k else retrieved_ids
    if not top_k or not relevant_ids:
        return 0.0

    # DCG
    dcg = 0.0
    for i, rid in enumerate(top_k):
        rel = 1.0 if rid in relevant_ids else 0.0
        dcg += rel / math.log2(i + 2)  # i+2 because log2(1)=0

    # Ideal DCG
    ideal_count = min(len(relevant_ids), len(top_k))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_count))

    return dcg / idcg if idcg > 0 else 0.0


def compute_rouge_l(prediction: str, reference: str) -> tuple[float, float, float]:
    """ROUGE-Lスコアを計算する(LCS方式)。

    Longest Common Subsequenceに基づいてPrecision, Recall, F1を返す。

    Args:
        prediction: 予測テキスト。
        reference: 正解テキスト。

    Returns:
        (precision, recall, f1) のタプル。
    """
    pred_tokens = prediction.split()
    ref_tokens = reference.split()

    if not pred_tokens or not ref_tokens:
        return 0.0, 0.0, 0.0

    # LCSのDPテーブル
    m, n = len(pred_tokens), len(ref_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_tokens[i - 1] == ref_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_length = dp[m][n]
    precision = lcs_length / m if m > 0 else 0.0
    recall = lcs_length / n if n > 0 else 0.0
    f1 = compute_f1(precision, recall)

    return precision, recall, f1


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """コサイン類似度を計算する。

    Args:
        vec_a: ベクトルA。
        vec_b: ベクトルB。

    Returns:
        コサイン類似度(-1.0〜1.0)。
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
