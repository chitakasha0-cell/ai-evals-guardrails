"""Retrieval, faithfulness, agent trajectory, and judge calibration metrics."""

from __future__ import annotations

import math

from pydantic import BaseModel

from ai_core.embeddings import tokenize
