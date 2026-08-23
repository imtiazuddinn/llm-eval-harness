"""Runner tests using a stubbed provider — no API calls."""

from __future__ import annotations

from llm_eval.metrics import exact_match, f1_score
from llm_eval.models import ModelResponse, Provider
from llm_eval.runner import EvalRunner
from llm_eval.types import TestCase


class StubProvider(Provider):
    """Deterministic provider that echoes a canned response per input."""

    name = "stub"
    model = "stub-1"

    def __init__(self, responses: dict[str, str]) -> None:
        self.responses = responses

    def complete(self, prompt: str, system: str | None = None, max_tokens: int = 1024) -> ModelResponse:
        return ModelResponse(
            text=self.responses.get(prompt, ""),
            input_tokens=len(prompt.split()),
            output_tokens=len(self.responses.get(prompt, "").split()),
            latency_ms=1.0,
            cost_usd=0.0,
        )


class FailingProvider(Provider):
    name = "failing"
    model = "fail-1"

    def complete(self, prompt: str, system: str | None = None, max_tokens: int = 1024) -> ModelResponse:
        raise RuntimeError("intentional test failure")


def test_all_pass() -> None:
    cases = [
        TestCase(id="q1", input="Capital of France?", expected="Paris"),
        TestCase(id="q2", input="Capital of Japan?", expected="Tokyo"),
    ]
    provider = StubProvider({"Capital of France?": "Paris", "Capital of Japan?": "Tokyo"})
    runner = EvalRunner(
        provider=provider,
        metrics={"exact_match": exact_match},
        metric_thresholds={"exact_match": 1.0},
    )
    results, summary = runner.run(cases, show_progress=False)

    assert len(results) == 2
    assert summary.n_passed == 2
    assert summary.n_failed == 0
    assert summary.n_errors == 0
    assert summary.pass_rate == 1.0
    assert summary.metric_means["exact_match"] == 1.0


def test_partial_failure() -> None:
    cases = [
        TestCase(id="a", input="foo", expected="bar"),
        TestCase(id="b", input="baz", expected="baz"),
    ]
    provider = StubProvider({"foo": "wrong", "baz": "baz"})
    runner = EvalRunner(
        provider=provider,
        metrics={"exact_match": exact_match},
        metric_thresholds={"exact_match": 1.0},
    )
    results, summary = runner.run(cases, show_progress=False)

    assert summary.n_passed == 1
    assert summary.n_failed == 1


def test_error_captured() -> None:
    cases = [TestCase(id="x", input="anything", expected="whatever")]
    runner = EvalRunner(provider=FailingProvider(), metrics={"f1": f1_score})
    results, summary = runner.run(cases, show_progress=False)

    assert len(results) == 1
    assert results[0].error is not None
    assert "RuntimeError" in results[0].error
    assert summary.n_errors == 1
    assert summary.n_passed == 0


def test_no_expected_no_metrics() -> None:
    """Cases without an expected answer just record the output."""
    cases = [TestCase(id="open1", input="Tell me a story")]
    provider = StubProvider({"Tell me a story": "Once upon a time..."})
    runner = EvalRunner(provider=provider)
    results, summary = runner.run(cases, show_progress=False)

    assert results[0].output == "Once upon a time..."
    assert results[0].metrics == []
    assert summary.n_passed == 1  # no failing metrics -> passes
