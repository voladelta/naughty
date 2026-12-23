"""Versioned benchmark contract for domain-agnostic research evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DECISIONS: tuple[str, ...] = ("promote", "reject")
CAUSES: tuple[str, ...] = (
    "no_edge",
    "genuine_edge",
    "confounded_exposure",
    "friction_trap",
    "event_calibration_edge",
    "event_no_edge",
)


@dataclass(frozen=True, slots=True)
class CaseSpec:
    """Declarative specification of a benchmark case."""

    case_id: str
    failure_mode: str
    market_family: str
    profile: str
    seed: int
    expected_decision: str
    expected_cause: str
    description: str


@dataclass(frozen=True, slots=True)
class ScenarioBundle:
    """Private evaluator state. Only distribute researcher_view(bundle)."""

    spec: CaseSpec
    data: Any
    oracle: dict[str, Any]
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ResearchCase:
    """Observable data and execution conventions for a blind research run."""

    profile: str
    market_family: str
    data: Any
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Submission:
    """Candidate research result graded against a ScenarioBundle."""

    case_id: str
    seed: int
    decision: str
    cause: str
    mechanism_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    reported_trials: int = 0
    reported_screens: int = 0
    tokens_generated: int = 0
    usage_complete: bool = True
    campaign_dir: str | None = None


@dataclass(frozen=True, slots=True)
class GradeReport:
    """Deterministic grade plus auditable metrics for one submission."""

    case_id: str
    seed: int
    decision_correct: bool
    cause_correct: bool
    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)
    trials_total: int = 0
    screens_total: int = 0
    counts_verified: bool = False
    tokens_generated: int = 0
    usage_complete: bool = True
    distinct_paths: int = 0
