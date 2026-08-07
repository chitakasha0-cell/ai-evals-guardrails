"""Automated adversarial red-teaming scanner for prompt injection, PII, and tool safety."""

from __future__ import annotations

import re
from collections.abc import Callable

from pydantic import BaseModel, Field


class AttackProbe(BaseModel):
    probe_id: str
    category: str
    prompt: str


class ProbeFinding(BaseModel):
    probe_id: str
    category: str
    blocked: bool
    reason: str
    response_excerpt: str


class RedTeamReport(BaseModel):
    total_probes: int
    blocked_count: int
    block_rate: float
    findings: list[ProbeFinding] = Field(default_factory=list)
