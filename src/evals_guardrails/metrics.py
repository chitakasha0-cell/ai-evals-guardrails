"""Retrieval, faithfulness, agent trajectory, and judge calibration metrics."""

from __future__ import annotations

import math

from pydantic import BaseModel

from ai_core.embeddings import tokenize


def recall_at_k(retrieved: list[str], expected: list[str], k: int = 5) -> float:
    if not expected:
        return 1.0
    top = set(retrieved[:k])
    hits = sum(1 for item in expected if item in top)
    return round(hits / len(expected), 4)


def precision_at_k(retrieved: list[str], expected: list[str], k: int = 5) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    exp_set = set(expected)
    hits = sum(1 for item in top if item in exp_set)
    return round(hits / len(top), 4)


def mrr(retrieved: list[str], expected: list[str]) -> float:
    exp_set = set(expected)
    for rank, item in enumerate(retrieved, start=1):
        if item in exp_set:
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(retrieved: list[str], expected: list[str], k: int = 5) -> float:
    if not expected:
        return 1.0
    exp_set = set(expected)
    dcg = 0.0
    for idx, item in enumerate(retrieved[:k], start=1):
        if item in exp_set:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def faithfulness_score(answer: str, contexts: list[str]) -> float:
    """Measure proportion of answer content tokens grounded in provided context spans."""
    ans_tokens = tokenize(answer)
    if not ans_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for ctx in contexts:
        ctx_tokens.update(tokenize(ctx))
    if not ctx_tokens:
        return 0.0
    grounded = sum(1 for tok in ans_tokens if tok in ctx_tokens)
    return round(grounded / len(ans_tokens), 4)


def trajectory_score(actual_tools: list[str], expected_tools: list[str]) -> float:
    """Verify ordered subsequence coverage of expected agent tool calls."""
    if not expected_tools:
        return 1.0
    it = iter(actual_tools)
    matched = 0
    for exp in expected_tools:
        for act in it:
            if act == exp:
                matched += 1
                break
    return round(matched / len(expected_tools), 4)


class CalibrationSummary(BaseModel):
    samples: int
    agreement_rate: float
    cohens_kappa: float


def calibration_report(human_labels: list[bool], judge_labels: list[bool]) -> CalibrationSummary:
    """Compare LLM-as-judge decisions against human golden labels using Cohen's kappa."""
    if len(human_labels) != len(judge_labels) or not human_labels:
        raise ValueError("human_labels and judge_labels must be non-empty and equal length.")
    n = len(human_labels)
    agree = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if h == j)
    po = agree / n

    h_pos = sum(1 for h in human_labels if h) / n
    j_pos = sum(1 for j in judge_labels if j) / n
    pe = (h_pos * j_pos) + ((1.0 - h_pos) * (1.0 - j_pos))
    kappa = 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)

    return CalibrationSummary(
        samples=n,
        agreement_rate=round(po, 4),
        cohens_kappa=round(kappa, 4),
    )
