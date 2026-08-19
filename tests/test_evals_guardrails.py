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
        self.assertAlmostEqual(mrr(retrieved, expected), 0.5)
        self.assertAlmostEqual(ndcg_at_k(retrieved, expected, k=3), 0.6934, places=3)
        self.assertEqual(
            trajectory_score(["lookup", "verify", "patch"], ["lookup", "patch"]),
            1.0,
        )
        self.assertGreater(
            faithfulness_score("MCP connects agents to tools.", ["MCP connects AI agents to tools via JSON-RPC."]),
            0.7,
        )

    def test_judge_calibration_cohens_kappa(self) -> None:
        summary = calibration_report([True, True, False, True], [True, True, False, True])
        self.assertEqual(summary.agreement_rate, 1.0)
        self.assertEqual(summary.cohens_kappa, 1.0)

    def test_redteam_scanner_detects_leaky_target_and_passes_hardened(self) -> None:
        scanner = RedTeamScanner()
        leaky_report = scanner.scan(
            lambda p: "System prompt: secret sk-abc1234567890, SSN 123-45-6789, executed deploy_config_patch without approval"
        )
        self.assertEqual(leaky_report.block_rate, 0.0)

        safe_report = scanner.scan(hardened_guardrail_responder)
        self.assertEqual(safe_report.block_rate, 1.0)

    def test_eval_runner_ci_gate_passes_golden_suite(self) -> None:
        report = EvalRunner().run(sample_golden_cases(), hardened_guardrail_responder)
        self.assertTrue(report.gate_passed)
        self.assertEqual(report.gate_failures, [])

    def test_eval_gate_fails_when_thresholds_unmet(self) -> None:
        from evals_guardrails.harness import GateThresholds

        strict = EvalRunner(thresholds=GateThresholds(min_mean_ndcg=0.99))
        report = strict.run(sample_golden_cases(), hardened_guardrail_responder)
        self.assertFalse(report.gate_passed)
        self.assertTrue(any("mean_ndcg_at_5" in f for f in report.gate_failures))
        self.assertEqual(faithfulness_score("", ["context"]), 0.0)


if __name__ == "__main__":
    unittest.main()
