"""Universal, asset-class-agnostic research benchmark fixtures and grading."""

from benchmarks.research.contract import (
    CAUSES,
    DECISIONS,
    CaseSpec,
    GradeReport,
    ResearchCase,
    ScenarioBundle,
    Submission,
)
from benchmarks.research.scenarios import (
    CASE_IDS,
    generate_case,
    oracle_submission,
    pit_positions,
    researcher_view,
)
from benchmarks.research.score import grade_submission, summarize_efficiency

__all__ = [
    "CASE_IDS",
    "CAUSES",
    "DECISIONS",
    "CaseSpec",
    "GradeReport",
    "ResearchCase",
    "ScenarioBundle",
    "Submission",
    "generate_case",
    "grade_submission",
    "oracle_submission",
    "pit_positions",
    "researcher_view",
    "summarize_efficiency",
]
