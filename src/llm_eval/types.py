"""Shared types for the eval harness."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class TestCase(BaseModel):
    """A single test case fed to the eval runner."""

    __test__ = False  # tell pytest not to collect this as a test class

    id: str
    input: str
    expected: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricScore(BaseModel):
    """A single metric's score for one test case."""

    name: str
    score: float
    passed: bool | None = None
    detail: str | None = None


class EvalResult(BaseModel):
    """Result of running one test case."""

    case_id: str
    input: str
    expected: str | None
    output: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    metrics: list[MetricScore] = Field(default_factory=list)
    error: str | None = None

    @property
    def passed(self) -> bool:
        """Case passes if all pass/fail metrics passed and no error."""
        if self.error:
            return False
        pf = [m.passed for m in self.metrics if m.passed is not None]
        return all(pf) if pf else True


class RunSummary(BaseModel):
    """Aggregate summary of a run."""

    started_at: datetime
    finished_at: datetime
    provider: str
    model: str
    n_cases: int
    n_passed: int
    n_failed: int
    n_errors: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    mean_latency_ms: float
    metric_means: dict[str, float] = Field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        return self.n_passed / self.n_cases if self.n_cases else 0.0

    @property
    def wall_seconds(self) -> float:
        return (self.finished_at - self.started_at).total_seconds()
