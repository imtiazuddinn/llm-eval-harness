"""Provider abstraction. Anthropic is first-class; OpenAI is opt-in.

Design note: we keep this thin. Real evaluation harnesses conflate provider APIs and
metrics; separating them lets you swap providers without touching test logic.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import anthropic


@dataclass(frozen=True)
class ModelResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    raw: object | None = None


class Provider(ABC):
    """Minimal provider interface. Subclass to add OpenAI, local models, etc."""

    name: str
    model: str

    @abstractmethod
    def complete(self, prompt: str, system: str | None = None, max_tokens: int = 1024) -> ModelResponse:
        ...


# Prices per 1M tokens (USD). Update when Anthropic pricing changes.
_ANTHROPIC_PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


def _price_for(model: str) -> tuple[float, float]:
    for prefix, price in _ANTHROPIC_PRICING.items():
        if model.startswith(prefix):
            return price
    # Unknown model — cost tracked as zero rather than guessing.
    return (0.0, 0.0)


class AnthropicProvider(Provider):
    """Anthropic Messages API provider with adaptive thinking support."""

    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-opus-4-7",
        api_key: str | None = None,
        thinking: bool = False,
        effort: str | None = None,
    ) -> None:
        self.model = model
        self.thinking = thinking
        self.effort = effort
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self._in_price, self._out_price = _price_for(model)

    def complete(self, prompt: str, system: str | None = None, max_tokens: int = 1024) -> ModelResponse:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        if self.thinking:
            kwargs["thinking"] = {"type": "adaptive"}
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}

        start = time.perf_counter()
        response = self._client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000

        text = "".join(block.text for block in response.content if block.type == "text")
        in_tokens = response.usage.input_tokens
        out_tokens = response.usage.output_tokens
        cost = (in_tokens * self._in_price + out_tokens * self._out_price) / 1_000_000

        return ModelResponse(
            text=text,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
            raw=response,
        )
