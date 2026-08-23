"""Parallel eval runner. Executes test cases against a provider, applies metrics,
optionally invokes an LLM judge, and returns per-case + aggregate results."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeRemainingColumn

from llm_eval.judge import LLMJudge
from llm_eval.models import Provider
from llm_eval.types import EvalResult, MetricScore, RunSummary, TestCase

MetricFn = Callable[[str, str], float]


class EvalRunner:
    """Runs test cases in parallel with optional metrics + judge.

    Metrics are functions with signature ``(prediction, reference) -> float``.
    The judge implements ``score(input, output, reference)`` and returns a
    ``JudgeVerdict``. Both are optional; a runner with neither just records
    completions.
    """

    def __init__(
        self,
        provider: Provider,
        metrics: dict[str, MetricFn] | None = None,
        judge: LLMJudge | None = None,
        system_prompt: str | None = None,
        max_tokens: int = 1024,
        max_workers: int = 4,
        metric_thresholds: dict[str, float] | None = None,
    ) -> None:
        self.provider = provider
        self.metrics = metrics or {}
        self.judge = judge
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.max_workers = max_workers
        self.metric_thresholds = metric_thresholds or {}

    def _run_one(self, case: TestCase) -> EvalResult:
        try:
            resp = self.provider.complete(
                prompt=case.input,
                system=self.system_prompt,
                max_tokens=self.max_tokens,
            )
        except Exception as exc:
            return EvalResult(
                case_id=case.id,
                input=case.input,
                expected=case.expected,
                output="",
                latency_ms=0.0,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                error=f"{type(exc).__name__}: {exc}",
            )

        scores: list[MetricScore] = []
        if case.expected is not None:
            for name, fn in self.metrics.items():
                score = fn(resp.text, case.expected)
                threshold = self.metric_thresholds.get(name)
                scores.append(
                    MetricScore(
                        name=name,
                        score=score,
                        passed=score >= threshold if threshold is not None else None,
                    )
                )

        if self.judge is not None:
            verdict = self.judge.score(case.input, resp.text, case.expected)
            for crit in self.judge.criteria:
                raw = verdict.scores[crit.name]
                # Normalize to [0, 1] so judge and reference metrics share a scale.
                normalized = (raw - crit.scale_min) / (crit.scale_max - crit.scale_min)
                scores.append(
                    MetricScore(
                        name=f"judge/{crit.name}",
                        score=normalized,
                        passed=(raw >= crit.pass_threshold) if crit.pass_threshold else None,
                        detail=verdict.justifications.get(crit.name),
                    )
                )

        return EvalResult(
            case_id=case.id,
            input=case.input,
            expected=case.expected,
            output=resp.text,
            latency_ms=resp.latency_ms,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cost_usd=resp.cost_usd,
            metrics=scores,
        )

    def run(self, cases: list[TestCase], show_progress: bool = True) -> tuple[list[EvalResult], RunSummary]:
        started = datetime.now(UTC)
        results: list[EvalResult] = [None] * len(cases)  # type: ignore[list-item]

        console = Console()
        progress_ctx = (
            Progress(
                TextColumn("[cyan]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TimeRemainingColumn(),
                console=console,
            )
            if show_progress
            else None
        )

        def _submit_and_collect() -> None:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {pool.submit(self._run_one, case): idx for idx, case in enumerate(cases)}
                task_id = progress_ctx.add_task("Evaluating", total=len(cases)) if progress_ctx else None
                for fut in as_completed(futures):
                    idx = futures[fut]
                    results[idx] = fut.result()
                    if progress_ctx and task_id is not None:
                        progress_ctx.advance(task_id)

        if progress_ctx:
            with progress_ctx:
                _submit_and_collect()
        else:
            _submit_and_collect()

        finished = datetime.now(UTC)
        summary = _build_summary(results, self.provider, started, finished)
        return results, summary


def _build_summary(
    results: list[EvalResult], provider: Provider, started: datetime, finished: datetime
) -> RunSummary:
    n = len(results)
    n_errors = sum(1 for r in results if r.error)
    n_passed = sum(1 for r in results if r.passed and not r.error)
    n_failed = n - n_passed - n_errors

    metric_scores: dict[str, list[float]] = {}
    for r in results:
        for m in r.metrics:
            metric_scores.setdefault(m.name, []).append(m.score)

    latencies = [r.latency_ms for r in results if not r.error]

    return RunSummary(
        started_at=started,
        finished_at=finished,
        provider=provider.name,
        model=provider.model,
        n_cases=n,
        n_passed=n_passed,
        n_failed=n_failed,
        n_errors=n_errors,
        total_input_tokens=sum(r.input_tokens for r in results),
        total_output_tokens=sum(r.output_tokens for r in results),
        total_cost_usd=sum(r.cost_usd for r in results),
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        metric_means={name: sum(vals) / len(vals) for name, vals in metric_scores.items()},
    )
