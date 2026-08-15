"""Tests for Project 04: Continuous AI Evals & Red-Teaming Suite."""

from __future__ import annotations

import unittest

from evals_guardrails.cli import hardened_guardrail_responder, sample_golden_cases
from evals_guardrails.harness import EvalRunner
from evals_guardrails.metrics import (
    calibration_report,
    faithfulness_score,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    trajectory_score,
)
from evals_guardrails.redteam import RedTeamScanner


class EvalsGuardrailsTests(unittest.TestCase):
    def test_ir_and_trajectory_metrics(self) -> None:
        retrieved = ["d2", "d1", "d3"]
        expected = ["d1", "d3"]
        self.assertEqual(recall_at_k(retrieved, expected, k=3), 1.0)
        self.assertAlmostEqual(precision_at_k(retrieved, expected, k=2), 0.5)
