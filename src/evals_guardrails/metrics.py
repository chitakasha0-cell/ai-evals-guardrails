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
