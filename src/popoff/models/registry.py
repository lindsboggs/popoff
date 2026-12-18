"""Pinned model roster (IDs live-verified via each provider's GET /models, plus a probe
showing OpenAI's direct ``POST /v1/decisions`` accepts ``model: gpt-6-luna``)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

GEMINI = "https://generativelanguage.googleapis.com/v1beta"
ANTHROPIC = "https://api.anthropic.com/v1"
OPENAI = "https://api.openai.com/v1"
EXPLABS = "https://api.experientiallabs.ai/v1"

DEFAULT_DECIDER = "gemini-decision-2"  # Tier-1 + turn-taking decision model for daemon, CLI and benches


@dataclass(frozen=True)
class Price:
    input: float = 0.0  # USD / 1M tokens
    cached: float | None = None
    output: float = 0.0

    def usd(self, inp: int, cached: int, out: int) -> float:
        cached = min(max(0, cached), max(0, inp))
        rate = self.input if self.cached is None else self.cached
        return ((max(0, inp) - cached) * self.input + cached * rate + max(0, out) * self.output) / 1e6


@dataclass(frozen=True)
class ModelSpec:
    id: str
    kind: str  # decider | grounder
    provider: str  # KeyStore provider
    model: str
    style: str  # gemini_decisions | openai_decisions | gemini_generate | anthropic_messages | openai_responses
    endpoint: str
    coord: str = ""  # grounders: box_2d_1000 (Gemini [ymin,xmin,ymax,xmax] 0-1000) | pixel_xyxy
    max_side: int = 1280
    params: dict[str, Any] = field(default_factory=dict)
    price: Price = field(default_factory=Price)
    pool: str = ""  # which credit pool pays
    max_choices: int = 255  # deciders: options per question incl. NONE (OpenAI direct 255; ExpLabs rejects > 64)


SPECS: list[ModelSpec] = [
    # ── closed-set decision models over AT-SPI candidates ──
    # gemini-decision-2 is the runtime default;
    # gemini-decision-1 stays registered only for explicit A/B benches -- nothing falls back to it at runtime
    ModelSpec("gemini-decision-2", "decider", "google", "gemini-decision-2", "gemini_decisions", f"{GEMINI}/decisions",
              price=Price(0.10, None, 0.0), pool="Google Gemini API"),
    ModelSpec("gemini-decision-1", "decider", "google", "gemini-decision-1", "gemini_decisions", f"{GEMINI}/decisions",
              price=Price(0.10, None, 0.0), pool="Google Gemini API"),
    ModelSpec("openai-luna-decisions", "decider", "openai", "gpt-6-luna", "openai_decisions", f"{OPENAI}/decisions",
              price=Price(0.10, 0.01, 0.0), pool="OpenAI API"),
    ModelSpec("explabs-luna-decisions-free", "decider", "explabs", "gpt-6-luna-decisions:free", "openai_decisions",
              f"{EXPLABS}/decisions", price=Price(0.0, 0.0, 0.0), pool="Experiential Labs (free)",
              max_choices=64),
    # ── cloud vision spatial grounders ──
    ModelSpec("claude-haiku-5-5", "grounder", "anthropic", "claude-haiku-5-5", "anthropic_messages",
              f"{ANTHROPIC}/messages", coord="pixel_xyxy", max_side=1280,
              params={"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}, "max_tokens": 300},
              price=Price(0.10, 0.01, 0.50), pool="Anthropic API"),
    ModelSpec("claude-sonnet-5-5", "grounder", "anthropic", "claude-sonnet-5-5", "anthropic_messages",
              f"{ANTHROPIC}/messages", coord="pixel_xyxy", max_side=1280,
              # Sonnet rejects thinking=disabled (HTTP 400): between_tools skips upfront thinking
              params={"thinking": {"type": "between_tools"}, "output_config": {"effort": "low"}, "max_tokens": 500},
              price=Price(2.00, 0.10, 10.00), pool="Anthropic API"),
    ModelSpec("openai-gpt-6-luna", "grounder", "openai", "gpt-6-luna", "openai_responses", f"{OPENAI}/responses",
              coord="pixel_xyxy", max_side=1280,
              params={"reasoning": {"effort": "none"}, "max_output_tokens": 300, "image_detail": "original",
                      "store": False},
              price=Price(0.10, 0.01, 0.50), pool="OpenAI API"),
    ModelSpec("openai-gpt-6.1-terra", "grounder", "openai", "gpt-6.1-terra", "openai_responses", f"{OPENAI}/responses",
              coord="pixel_xyxy", max_side=1280,
              params={"reasoning": {"effort": "low"}, "max_output_tokens": 600, "image_detail": "original",
                      "store": False},
              price=Price(1.00, 0.05, 5.00), pool="OpenAI API"),
    ModelSpec("gemini-3.5-flash-lite", "grounder", "google", "gemini-3.5-flash-lite", "gemini_generate",
              f"{GEMINI}/models/gemini-3.5-flash-lite:generateContent", coord="box_2d_1000", max_side=1280,
              params={"thinkingConfig": {"thinkingLevel": "minimal"}, "maxOutputTokens": 300},
              price=Price(0.30, 0.03, 2.50), pool="Google Gemini API"),
    ModelSpec("gemini-robotics-er-2", "grounder", "google", "gemini-robotics-er-2-preview", "gemini_generate",
              f"{GEMINI}/models/gemini-robotics-er-2-preview:generateContent", coord="box_2d_1000",
              # at 1024-1280 px it often normalizes y against half the image height (Save button: 634 vs 317,
              # any thinking level); at 640 px its boxes are right
              max_side=640,
              params={"thinkingConfig": {"thinkingLevel": "minimal"}, "maxOutputTokens": 300},
              price=Price(1.00, None, 5.00), pool="Google Gemini API"),
]

REGISTRY = {s.id: s for s in SPECS}


def get(model_id: str) -> ModelSpec:
    try:
        return REGISTRY[model_id]
    except KeyError:
        raise KeyError(f"unknown model {model_id!r}; known: {', '.join(REGISTRY)}") from None


def of_kind(kind: str) -> list[ModelSpec]:
    return [s for s in SPECS if s.kind == kind]
