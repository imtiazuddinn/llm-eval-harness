"""Report writers: CSV per-case, JSON summary. Kept minimal — no HTML render logic
in v0.1; a rich Console table is printed for terminal viewing."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from llm_eval.types import EvalResult, RunSummary


def write_csv(results: list[EvalResult], path: Path) -> None:
    """Per-case CSV with one column per metric."""
    path.parent.mkdir(parents=True, exist_ok=True)
    metric_names = sorted({m.name for r in results for m in r.metrics})

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["case_id", "passed", "latency_ms", "input_tokens", "output_tokens", "cost_usd",
             *metric_names, "error", "output"]
        )
        for r in results:
            metric_map = {m.name: m.score for m in r.metrics}
            writer.writerow([
                r.case_id,
                r.passed,
                round(r.latency_ms, 1),
                r.input_tokens,
                r.output_tokens,
                round(r.cost_usd, 6),
                *[metric_map.get(n, "") for n in metric_names],
                r.error or "",
                r.output.replace("\n", " ")[:500],
            ])


def write_json(summary: RunSummary, results: list[EvalResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summary.model_dump(mode="json"),
        "results": [r.model_dump(mode="json") for r in results],
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def print_summary(summary: RunSummary) -> None:
    console = Console()
    tbl = Table(title=f"Eval Summary — {summary.provider}/{summary.model}", show_header=False)
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Value", style="green")

    tbl.add_row("Cases", str(summary.n_cases))
    tbl.add_row("Passed", f"{summary.n_passed} ({summary.pass_rate:.1%})")
    tbl.add_row("Failed", str(summary.n_failed))
    tbl.add_row("Errors", str(summary.n_errors))
    tbl.add_row("Mean latency", f"{summary.mean_latency_ms:.0f} ms")
    tbl.add_row("Wall time", f"{summary.wall_seconds:.1f} s")
    tbl.add_row(
        "Tokens",
        f"in={summary.total_input_tokens:,} out={summary.total_output_tokens:,}",
    )
    tbl.add_row("Total cost", f"${summary.total_cost_usd:.4f}")

    for name, mean in sorted(summary.metric_means.items()):
        tbl.add_row(f"  {name}", f"{mean:.3f}")

    console.print(tbl)
