"""Judge tests use a mocked Anthropic client to keep them offline + deterministic."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from llm_eval.judge import LLMJudge, RubricCriterion, _strip_json_fence


def _fake_response(payload: dict) -> MagicMock:
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = json.dumps(payload)
    resp = MagicMock()
    resp.content = [text_block]
    return resp


def test_score_returns_verdict() -> None:
    criteria = [
        RubricCriterion(name="accuracy", description="Is it factually correct?", pass_threshold=4),
        RubricCriterion(name="clarity", description="Is it easy to read?"),
    ]
    judge = LLMJudge(criteria=criteria)
    judge._client = MagicMock()
    judge._client.messages.create.return_value = _fake_response(
        {
            "scores": {"accuracy": 5, "clarity": 4},
            "justifications": {"accuracy": "correct", "clarity": "readable"},
        }
    )

    verdict = judge.score("What is 2+2?", "4")
    assert verdict.scores["accuracy"] == 5
    assert verdict.scores["clarity"] == 4
    assert verdict.overall_pass is True


def test_pass_threshold_fails_on_low_score() -> None:
    criteria = [RubricCriterion(name="accuracy", description="...", pass_threshold=4)]
    judge = LLMJudge(criteria=criteria)
    judge._client = MagicMock()
    judge._client.messages.create.return_value = _fake_response(
        {"scores": {"accuracy": 2}, "justifications": {"accuracy": "wrong"}}
    )

    verdict = judge.score("q", "a")
    assert verdict.overall_pass is False


def test_strip_json_fence() -> None:
    assert _strip_json_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert _strip_json_fence('```\n{"a": 1}\n```') == '{"a": 1}'
    assert _strip_json_fence('{"a": 1}') == '{"a": 1}'


def test_empty_criteria_rejected() -> None:
    with pytest.raises(ValueError):
        LLMJudge(criteria=[])
