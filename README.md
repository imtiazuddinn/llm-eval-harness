# llm-eval-harness

[![test](https://github.com/imtiazuddinn/llm-eval-harness/actions/workflows/test.yml/badge.svg)](https://github.com/imtiazuddinn/llm-eval-harness/actions/workflows/test.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A lightweight, provider-agnostic evaluation harness for large language models. Ships deterministic reference metrics (Exact Match, token F1, ROUGE-L, fuzzy) and an LLM-as-judge with rubric-based scoring, runs cases in parallel, and writes per-case CSV plus a run summary in JSON.

## Contents

- [Requirements](#requirements)
- [Install](#install)
- [Quick start — CLI](#quick-start--cli)
- [Quick start — Python](#quick-start--python)
- [Dataset format](#dataset-format)
- [Rubric format](#rubric-format)
- [Reference](#reference)
- [Cost tracking](#cost-tracking)
- [Development](#development)
- [Roadmap](#roadmap)
- [License](#license)

## Requirements

- Python 3.11 or later
- An `ANTHROPIC_API_KEY` (only if you use the built-in `AnthropicProvider` or the LLM judge — reference metrics run offline)

## Install

```bash
uv pip install -e .
# or
pip install -e .
```

Set your API key if you plan to call Anthropic:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Quick start — CLI

Run reference metrics against a JSONL dataset:

```bash
llm-eval run examples/qa_dataset.jsonl \
    --model claude-haiku-4-5 \
    --metrics exact_match,f1,rouge_l \
    --system "Answer in as few words as possible. No preamble."
```

Add rubric-based LLM judging on top:

```bash
llm-eval run examples/qa_dataset.jsonl \
    --model claude-haiku-4-5 \
    --metrics exact_match,f1 \
    --rubric examples/rubric.json \
    --judge-model claude-sonnet-4-6
```

Expected output:

```
                        Eval Summary — anthropic/claude-haiku-4-5
┌─────────────────────┬─────────────────────────────────────────────┐
│ Cases               │ 8                                           │
│ Passed              │ 7 (87.5%)                                   │
│ Failed              │ 1                                           │
│ Errors              │ 0                                           │
│ Mean latency        │ 412 ms                                      │
│ Wall time           │ 1.8 s                                       │
│ Tokens              │ in=127 out=42                               │
│ Total cost          │ $0.0004                                     │
│   exact_match       │ 0.875                                       │
│   f1                │ 0.923                                       │
│   judge/correctness │ 0.900                                       │
└─────────────────────┴─────────────────────────────────────────────┘
```

Per-case CSV and JSON summary are written to `./runs/`.

## Quick start — Python

```python
from llm_eval import (
    AnthropicProvider, EvalRunner, LLMJudge, RubricCriterion,
    TestCase, exact_match, f1_score,
)

cases = [
    TestCase(id="q1", input="Capital of France?", expected="Paris"),
    TestCase(id="q2", input="Chemical symbol for gold?", expected="Au"),
]

judge = LLMJudge(
    criteria=[
        RubricCriterion(name="correctness", description="Factual accuracy.", pass_threshold=4),
    ],
    model="claude-sonnet-4-6",
)

runner = EvalRunner(
    provider=AnthropicProvider(model="claude-haiku-4-5"),
    metrics={"exact_match": exact_match, "f1": f1_score},
    metric_thresholds={"exact_match": 1.0, "f1": 0.5},
    judge=judge,
    max_workers=4,
)

results, summary = runner.run(cases)
```

See [`examples/quickstart.py`](examples/quickstart.py) for the full runnable version.

## Dataset format

JSONL, one case per line:

```jsonl
{"id": "q1", "input": "What is 2+2?", "expected": "4"}
{"id": "q2", "input": "Tell me a story", "metadata": {"category": "open"}}
```

`expected` is optional. Omit it for open-ended cases that are only judged by the LLM judge.

## Rubric format

JSON array, one criterion per object:

```json
[
  {
    "name": "correctness",
    "description": "Does the answer contain the factually correct information?",
    "scale_min": 1,
    "scale_max": 5,
    "pass_threshold": 4
  }
]
```

`pass_threshold` is optional. If set, cases scoring below it are marked failed.

## Reference

### Metrics

Every built-in metric has signature `(prediction: str, reference: str) -> float` and returns a score in `[0, 1]`. Register a custom metric by passing the callable into `EvalRunner(metrics={...})`.

| Metric        | Description                                                         |
|---------------|---------------------------------------------------------------------|
| `exact_match` | Returns 1.0 if the normalized strings match exactly, else 0.0.       |
| `f1_score`    | Token-level F1 after SQuAD-style normalization.                      |
| `rouge_l`     | ROUGE-L F-measure (LCS-based, β = 1.2).                              |
| `fuzzy_ratio` | Normalized Levenshtein similarity via `rapidfuzz`.                   |

### `LLMJudge`

```python
LLMJudge(
    criteria: list[RubricCriterion],
    model: str = "claude-opus-4-7",
    api_key: str | None = None,
)
```

`score(input_text, output_text, reference=None) -> JudgeVerdict` runs a single judgment. The system prompt is cached (ephemeral), so repeated calls in a run reuse the cached prefix.

### `EvalRunner`

```python
EvalRunner(
    provider: Provider,
    metrics: dict[str, MetricFn] | None = None,
    judge: LLMJudge | None = None,
    system_prompt: str | None = None,
    max_tokens: int = 1024,
    max_workers: int = 4,
    metric_thresholds: dict[str, float] | None = None,
)
```

`run(cases, show_progress=True) -> (list[EvalResult], RunSummary)`.

### `Provider`

Abstract base with one method: `complete(prompt, system, max_tokens) -> ModelResponse`. `AnthropicProvider` implements it against `client.messages.create`, with adaptive thinking and effort support.

## Cost tracking

Per-request cost is computed from `usage.input_tokens`, `usage.output_tokens`, and per-model prices defined in `_ANTHROPIC_PRICING` in `models.py`. `total_cost_usd` in the run summary is exact for known models and zero for unknown ones. Update the pricing table when Anthropic changes prices.

## Development

```bash
uv pip install -e ".[dev]"
pytest
ruff check src/ tests/
ruff format src/ tests/
```

Tests are fully offline. The judge tests mock the Anthropic client so no network calls are made.

## Roadmap

- Additional provider adapters (OpenAI, Bedrock, Vertex, local Ollama/vLLM)
- HTML report with per-case drill-down
- Batches API support for larger runs at 50% cost
- Async runner alternative to the thread-pool executor

## License

MIT
