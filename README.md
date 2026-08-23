# llm-eval-harness

A lightweight, provider-agnostic **LLM evaluation harness** with reference metrics, LLM-as-judge scoring, and parallel execution. Built for engineers who need to answer *"is my model actually better?"* without adopting a heavyweight framework.

## Why this exists

Most LLM evaluation tools are either **too small** (a `for` loop with `exact_match`) or **too big** (a full observability platform you'd rather not deploy). This one sits in the middle:

- Deterministic reference metrics (EM, F1, ROUGE-L, fuzzy) — no network needed
- **LLM-as-judge** with per-criterion rubrics, structured output, and prompt caching
- Parallel execution with cost + latency tracking per case
- CSV + JSON reports, terminal summary
- Provider-swappable (Anthropic first-class; add OpenAI, local models via subclass)

## Install

```bash
uv pip install -e .
# or
pip install -e .
```

Set your API key:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Quick start — CLI

Run 8 factual QA cases against Haiku 4.5 with reference metrics:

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

Output:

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
    criteria=[RubricCriterion(name="correctness", description="Factual accuracy.", pass_threshold=4)],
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

`expected` is optional — omit for open-ended cases judged only by the LLM judge.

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

`pass_threshold` is optional. If set, cases below it are marked failed.

## Architecture

```
    TestCase          ┌──────────────┐         MetricScore
        │             │              │              │
        ▼             │              ▼              ▼
   ┌─────────┐   ┌────────────┐   ┌─────────┐   ┌────────┐
   │ Runner  │──▶│  Provider  │──▶│ Metrics │──▶│  Judge │
   │(threads)│   │(Anthropic) │   │(EM, F1) │   │(rubric)│
   └─────────┘   └────────────┘   └─────────┘   └────────┘
        │
        ▼
   EvalResult ─▶ Report (CSV / JSON / console table)
```

Design principles:

- **Metrics are functions** `(prediction, reference) -> float`. Add your own by passing them in the `metrics` dict.
- **Provider is an interface.** `AnthropicProvider` ships out of the box; subclass `Provider` for OpenAI, Bedrock, local models, etc.
- **Judge is optional.** Reference metrics run without any API call.
- **Cost + latency tracked per case**, aggregated in the summary.

## Cost tracking

Prices are hard-coded per model in `models.py`. `total_cost_usd` in the summary is exact for known models, zero for unknown models. Update `_ANTHROPIC_PRICING` when pricing changes.

## Development

```bash
uv pip install -e ".[dev]"
pytest                      # runs unit tests (no network)
ruff check src/ tests/
ruff format src/ tests/
```

Tests are fully offline — the judge tests mock the Anthropic client.

## Roadmap

- OpenAI / Bedrock / Vertex provider adapters
- HTML report with per-case drill-down
- Batches API support for cost-efficient large runs
- Streaming metric evaluation for slow judges

## License

MIT
