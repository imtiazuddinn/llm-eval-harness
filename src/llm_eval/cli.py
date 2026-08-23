"""Command-line interface: ``llm-eval run <dataset.jsonl> [options]``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from llm_eval.judge import LLMJudge, RubricCriterion
from llm_eval.metrics import exact_match, f1_score, fuzzy_ratio, rouge_l
from llm_eval.models import AnthropicProvider
from llm_eval.report import print_summary, write_csv, write_json
from llm_eval.runner import EvalRunner
from llm_eval.types import TestCase

app = typer.Typer(add_completion=False, help="Run LLM evaluations from a JSONL dataset.")


_BUILTIN_METRICS = {
    "exact_match": exact_match,
    "f1": f1_score,
    "rouge_l": rouge_l,
    "fuzzy": fuzzy_ratio,
}


def _load_dataset(path: Path) -> list[TestCase]:
    cases: list[TestCase] = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            data.setdefault("id", f"case-{i}")
            cases.append(TestCase(**data))
    return cases


def _load_rubric(path: Path) -> list[RubricCriterion]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [RubricCriterion(**c) for c in data]


@app.command()
def run(
    dataset: Annotated[Path, typer.Argument(help="Path to JSONL file with test cases")],
    model: Annotated[str, typer.Option("--model", "-m")] = "claude-opus-4-7",
    metrics: Annotated[str, typer.Option(help="Comma-separated metric names")] = "exact_match,f1",
    rubric: Annotated[Path | None, typer.Option(help="JSON rubric file for LLM judge")] = None,
    judge_model: Annotated[str, typer.Option()] = "claude-opus-4-7",
    system: Annotated[str | None, typer.Option(help="System prompt")] = None,
    max_tokens: Annotated[int, typer.Option()] = 1024,
    workers: Annotated[int, typer.Option("--workers", "-w")] = 4,
    thinking: Annotated[bool, typer.Option()] = False,
    effort: Annotated[str | None, typer.Option(help="low|medium|high|max")] = None,
    out_dir: Annotated[Path, typer.Option()] = Path("./runs"),
) -> None:
    """Run an evaluation and write reports."""
    cases = _load_dataset(dataset)
    typer.echo(f"Loaded {len(cases)} cases from {dataset}")

    metric_fns = {}
    for name in [m.strip() for m in metrics.split(",") if m.strip()]:
        if name not in _BUILTIN_METRICS:
            raise typer.BadParameter(
                f"Unknown metric '{name}'. Available: {', '.join(_BUILTIN_METRICS)}"
            )
        metric_fns[name] = _BUILTIN_METRICS[name]

    judge_obj = None
    if rubric is not None:
        criteria = _load_rubric(rubric)
        judge_obj = LLMJudge(criteria=criteria, model=judge_model)
        typer.echo(f"Judge enabled: {len(criteria)} criteria")

    provider = AnthropicProvider(model=model, thinking=thinking, effort=effort)
    runner = EvalRunner(
        provider=provider,
        metrics=metric_fns,
        judge=judge_obj,
        system_prompt=system,
        max_tokens=max_tokens,
        max_workers=workers,
    )

    results, summary = runner.run(cases)
    print_summary(summary)

    run_id = summary.started_at.strftime("%Y%m%d-%H%M%S")
    csv_path = out_dir / f"{run_id}.csv"
    json_path = out_dir / f"{run_id}.json"
    write_csv(results, csv_path)
    write_json(summary, results, json_path)
    typer.echo(f"\nWrote {csv_path}\nWrote {json_path}")


if __name__ == "__main__":
    app()
