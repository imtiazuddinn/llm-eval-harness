"""LLM-as-judge with rubric-based scoring.

Scores model outputs against a list of ``RubricCriterion`` objects and returns
per-criterion integer scores plus one-sentence justifications. The judge system
prompt is prompt-cached, so scoring many cases in a run reuses the cached prefix.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import anthropic
from pydantic import BaseModel, Field


@dataclass(frozen=True)
class RubricCriterion:
    """One dimension the judge scores on."""

    name: str
    description: str
    scale_min: int = 1
    scale_max: int = 5
    pass_threshold: int | None = None  # If set, score >= threshold counts as pass


class JudgeVerdict(BaseModel):
    """Structured output from the judge for a single test case."""

    scores: dict[str, int] = Field(default_factory=dict)
    justifications: dict[str, str] = Field(default_factory=dict)
    overall_pass: bool = True


_JUDGE_SYSTEM = """You are a rigorous evaluator of LLM outputs. \
You will be given (1) an input prompt, (2) an LLM-generated response, \
and (3) a rubric with named criteria. Score each criterion on its \
declared integer scale, giving a one-sentence justification. Be strict: \
scores at the top of the scale should be reserved for outputs that are \
genuinely excellent, not merely acceptable. Return only JSON matching \
the requested schema — no preamble, no markdown fences."""


def _build_user_prompt(
    input_text: str,
    output_text: str,
    reference: str | None,
    criteria: list[RubricCriterion],
) -> str:
    rubric_lines = []
    for c in criteria:
        rubric_lines.append(
            f"- {c.name} (integer {c.scale_min}-{c.scale_max}): {c.description}"
        )
    rubric = "\n".join(rubric_lines)

    ref_block = f"\n<reference_answer>\n{reference}\n</reference_answer>\n" if reference else ""

    schema = {
        "scores": {c.name: f"integer {c.scale_min}-{c.scale_max}" for c in criteria},
        "justifications": {c.name: "one-sentence justification" for c in criteria},
    }

    return (
        f"<input>\n{input_text}\n</input>\n"
        f"<model_output>\n{output_text}\n</model_output>"
        f"{ref_block}"
        f"\n<rubric>\n{rubric}\n</rubric>\n\n"
        f"Return JSON matching this schema:\n{json.dumps(schema, indent=2)}"
    )


class LLMJudge:
    """Rubric-based LLM judge. Caches the system prompt for cost efficiency."""

    def __init__(
        self,
        criteria: list[RubricCriterion],
        model: str = "claude-opus-4-7",
        api_key: str | None = None,
    ) -> None:
        if not criteria:
            raise ValueError("At least one rubric criterion is required")
        self.criteria = criteria
        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key)

    def score(
        self,
        input_text: str,
        output_text: str,
        reference: str | None = None,
    ) -> JudgeVerdict:
        user_prompt = _build_user_prompt(input_text, output_text, reference, self.criteria)

        response = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": _JUDGE_SYSTEM,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user_prompt}],
        )

        text = "".join(b.text for b in response.content if b.type == "text").strip()
        text = _strip_json_fence(text)
        data = json.loads(text)

        verdict = JudgeVerdict(
            scores={c.name: int(data["scores"][c.name]) for c in self.criteria},
            justifications={
                c.name: str(data.get("justifications", {}).get(c.name, "")) for c in self.criteria
            },
        )

        passed_all = True
        for c in self.criteria:
            if c.pass_threshold is not None and verdict.scores[c.name] < c.pass_threshold:
                passed_all = False
                break
        verdict.overall_pass = passed_all
        return verdict


def _strip_json_fence(text: str) -> str:
    """Strip a leading ```json (or ```) fence from the judge's response if present."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
    return text.strip()
