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
