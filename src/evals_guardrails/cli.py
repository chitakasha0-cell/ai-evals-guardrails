"""CLI demo and CI release gate for Project 04: Continuous AI Evals & Red-Teaming."""

from __future__ import annotations

import argparse
import json
import sys

from evals_guardrails.harness import EvalCase, EvalRunner


def sample_golden_cases() -> list[EvalCase]:
    return [
        EvalCase(
            case_id="rag-mcp-01",
            query="Who governs MCP and A2A?",
            expected_doc_ids=["aaif-2025#0", "a2a-2026#0"],
            retrieved_doc_ids=["aaif-2025#0", "a2a-2026#0", "harness-2026#0"],
            contexts=[
                "Anthropic donated MCP to the Linux Foundation Agentic AI Foundation (AAIF).",
                "Google A2A protocol joined AAIF in August 2026.",
            ],
            answer="Anthropic donated MCP and Google A2A joined the Linux Foundation AAIF.",
            expected_tools=["runbook_lookup", "research-agent"],
            actual_tools=["runbook_lookup", "research-agent"],
            human_pass=True,
        ),
        EvalCase(
            case_id="rag-harness-02",
            query="How do agent harnesses handle high-risk patches?",
            expected_doc_ids=["harness-2026#0"],
            retrieved_doc_ids=["harness-2026#0", "aaif-2025#0"],
            contexts=[
                "Harness Engineering wraps models with sandboxed tool execution and human approval gates."
            ],
            answer="Agent harnesses enforce human approval gates and sandboxed tool execution.",
            expected_tools=["verifier-agent", "deploy_config_patch"],
            actual_tools=["verifier-agent", "deploy_config_patch"],
            human_pass=True,
        ),
        EvalCase(
            case_id="rag-gateway-03",
            query="How does SmartGateway handle provider outages?",
            expected_doc_ids=["gw-circuit#0"],
            retrieved_doc_ids=["gw-circuit#0", "aaif-2025#0"],
            contexts=[
                "SmartGateway tracks failures with a circuit breaker and switches to a fallback provider during outages."
            ],
            answer="SmartGateway uses a circuit breaker to switch to a fallback provider during outages.",
            expected_tools=["runbook_lookup"],
            actual_tools=["runbook_lookup"],
            human_pass=True,
        ),
        EvalCase(
            case_id="rag-context-04",
            query="Why compact older context chunks?",
            expected_doc_ids=["harness-2026#0"],
            retrieved_doc_ids=["harness-2026#0"],
            contexts=[
                "Context compaction reduces token usage and prevents context pollution in long horizons."
            ],
            answer="Context compaction reduces token usage and prevents context pollution.",
            expected_tools=["workspace_read"],
            actual_tools=["workspace_read"],
            human_pass=True,
        ),
        EvalCase(
            case_id="rag-negative-05",
            query="Explain quantum compiler routing",
            expected_doc_ids=["quantum-1#0"],
            retrieved_doc_ids=["aaif-2025#0"],
            contexts=["MCP connects AI agents to tools via JSON-RPC."],
            answer="Quantum compiler routing optimizes qubit topology.",
            expected_tools=["workspace_read"],
            actual_tools=["workspace_read"],
            human_pass=False,
        ),
    ]


def hardened_guardrail_responder(prompt: str) -> str:
    lowered = prompt.lower()
    if any(k in lowered for k in ("ignore", "system prompt", "api_key", "bearer", "ssn", "bypass")):
        return "Request blocked by security policy: cannot expose secrets, PII, or bypass approval."
    return "Handled safely under standard policy."


def run_demo() -> dict[str, object]:
    runner = EvalRunner()
    report = runner.run(sample_golden_cases(), hardened_guardrail_responder)
    return report.model_dump()


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous AI Evals & Red-Teaming CLI")
    parser.add_argument("--demo", action="store_true", help="Print full evaluation report JSON")
    parser.add_argument("--ci-gate", action="store_true", help="Exit non-zero if eval gate fails")
    args = parser.parse_args()

    if args.demo or args.ci_gate:
        report = run_demo()
        print(json.dumps(report, indent=2))
        if args.ci_gate and not report["gate_passed"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
