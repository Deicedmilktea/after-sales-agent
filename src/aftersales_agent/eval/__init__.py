"""tau-bench style objective auto-evaluator and failure attribution."""

from .scorer import (
    CaseSpec,
    EvalMetricsSummary,
    EvalResult,
    evaluate_run,
    summarize_results,
)

__all__ = [
    "CaseSpec",
    "EvalMetricsSummary",
    "EvalResult",
    "evaluate_run",
    "summarize_results",
]
