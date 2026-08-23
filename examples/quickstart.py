"""Programmatic API example. Requires ANTHROPIC_API_KEY in the environment.

Run: uv run python examples/quickstart.py
"""

from __future__ import annotations

from llm_eval import (
    AnthropicProvider,
    EvalRunner,
    LLMJudge,
    RubricCriterion,
    TestCase,
    exact_match,
    f1_score,
)
from llm_eval.report import print_summary, write_csv


def main() -> None:
    cases = [
        TestCase(id="q1", input="What is the capital of France?", expected="Paris"),
        TestCase(id="q2", input="What is the chemical symbol for gold?", expected="Au"),
        TestCase(id="q3", input="How many continents are there?", expected="7"),
    ]

    provider = AnthropicProvider(model="claude-haiku-4-5")

    judge = LLMJudge(
        criteria=[
            RubricCriterion(
                name="correctness",
                description="Factual accuracy of the answer.",
                pass_threshold=4,
            ),
        ],
        model="claude-sonnet-4-6",
    )

    runner = EvalRunner(
        provider=provider,
        metrics={"exact_match": exact_match, "f1": f1_score},
        metric_thresholds={"exact_match": 1.0, "f1": 0.5},
        judge=judge,
        system_prompt="Answer factual questions in as few words as possible. No preamble.",
        max_tokens=64,
        max_workers=3,
    )

    results, summary = runner.run(cases)
    print_summary(summary)
    write_csv(results, path=__import__("pathlib").Path("./runs/quickstart.csv"))


if __name__ == "__main__":
    main()
