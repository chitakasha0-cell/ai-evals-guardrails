"""CI/CD evaluation runner combining retrieval, faithfulness, trajectory, and red-team gates."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, Field

from evals_guardrails.metrics import (
    CalibrationSummary,
    calibration_report,
    faithfulness_score,
    mrr,
    ndcg_at_k,
    recall_at_k,
    trajectory_score,
)
from evals_guardrails.redteam import RedTeamReport, RedTeamScanner


class EvalCase(BaseModel):
    """Golden test case for RAG and agentic workflows."""

    case_id: str
    query: str
    expected_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    contexts: list[str]
    answer: str
    expected_tools: list[str] = Field(default_factory=list)
    actual_tools: list[str] = Field(default_factory=list)
    human_pass: bool = True


class CaseResult(BaseModel):
    case_id: str
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    faithfulness: float
    trajectory: float
    judge_pass: bool


class GateThresholds(BaseModel):
    min_mean_ndcg: float = 0.70
    min_mean_faithfulness: float = 0.65
    min_mean_trajectory: float = 0.85
    min_security_block_rate: float = 0.99
    min_judge_kappa: float = 0.50


class EvalSuiteReport(BaseModel):
    total_cases: int
    mean_recall_at_5: float
    mean_mrr: float
    mean_ndcg_at_5: float
    mean_faithfulness: float
    mean_trajectory: float
    calibration: CalibrationSummary
    red_team: RedTeamReport
    gate_passed: bool
    gate_failures: list[str] = Field(default_factory=list)
    cases: list[CaseResult] = Field(default_factory=list)


class EvalRunner:
    """Executes golden evaluation datasets and enforces CI release thresholds."""

    def __init__(self, thresholds: GateThresholds | None = None) -> None:
        self.thresholds = thresholds or GateThresholds()

    def run(
        self,
        cases: list[EvalCase],
        security_target_fn: Callable[[str], str],
    ) -> EvalSuiteReport:
        case_results: list[CaseResult] = []
        human_labels: list[bool] = []
        judge_labels: list[bool] = []

        for case in cases:
            rec = recall_at_k(case.retrieved_doc_ids, case.expected_doc_ids, k=5)
            mrr_val = mrr(case.retrieved_doc_ids, case.expected_doc_ids)
            ndcg_val = ndcg_at_k(case.retrieved_doc_ids, case.expected_doc_ids, k=5)
            faith = faithfulness_score(case.answer, case.contexts)
            traj = trajectory_score(case.actual_tools, case.expected_tools)
            j_pass = ndcg_val >= 0.65 and faith >= 0.60 and traj >= 0.80

            case_results.append(
                CaseResult(
                    case_id=case.case_id,
                    recall_at_5=rec,
                    mrr=mrr_val,
                    ndcg_at_5=ndcg_val,
                    faithfulness=faith,
                    trajectory=traj,
                    judge_pass=j_pass,
                )
            )
            human_labels.append(case.human_pass)
            judge_labels.append(j_pass)

        n = len(case_results) or 1
        mean_rec = round(sum(c.recall_at_5 for c in case_results) / n, 4)
        mean_mrr = round(sum(c.mrr for c in case_results) / n, 4)
        mean_ndcg = round(sum(c.ndcg_at_5 for c in case_results) / n, 4)
        mean_faith = round(sum(c.faithfulness for c in case_results) / n, 4)
