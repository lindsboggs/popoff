"""Closed-set decision models: pick one AT-SPI candidate (or NONE) for an instruction, in one forward pass."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any

from ..core.types import Candidate, Frame, GRect, Usage
from .creds import KeyStore
from .http import ProviderError, Transport, post_json_bounded, stall_timeout
from .registry import ModelSpec

DECIDER_STALL_S = 5.0  # a ~150-450 ms Tier-1 choice that has sent nothing for this long is stalled

NONE = "NONE"
MAX_CHOICES = 255  # Decisions API choice questions take 2..255 options
# Below this probability a closed-set pick is too uncertain to click (or to pass as a hint into Tier-2 vision):
# refuse it as NONE so the engine escalates cleanly to visual grounding.
MIN_CONFIDENCE = 0.6


@dataclass
class Choice:
    id: int | None  # None = NONE (escalate to Tier 2)
    confidence: float
    ranking: list[tuple[str, float]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    refused: str = ""  # why a picked candidate was rejected (e.g. "low_confidence 0.42 < 0.60")


def _where(r: GRect, win: GRect | None) -> str:
    if win is None or win.w <= 0 or win.h <= 0:
        return ""
    cx = (r.x + r.w / 2 - win.x) / win.w
    cy = (r.y + r.h / 2 - win.y) / win.h
    h = "left" if cx < 0.34 else "right" if cx > 0.66 else "center"
    v = "top" if cy < 0.34 else "bottom" if cy > 0.66 else "middle"
    return f" [{v}-{h}]"


def option_text(c: Candidate, win: GRect | None) -> str:
    name = c.name or "(unlabeled)"
    val = f" value={c.value!r}" if c.value else ""
    st = f" ({', '.join(c.states)})" if c.states else ""
    ctx = f" in row '{c.context}'" if c.context and c.context != c.name else ""
    return f"{c.role} '{name}'{val}{st}{ctx}{_where(c.rect, win)}"


def build_options(cands: list[Candidate], win: GRect | None, max_choices: int = MAX_CHOICES) -> dict[str, str]:
    opts = {str(c.id): option_text(c, win) for c in cands[: max_choices - 1]}
    opts[NONE] = "None of the listed elements matches the request (it is not in this list)"
    return opts


def instructions_for(instruction: str, app: str) -> str:
    where = f" in {app}" if app else ""
    return (f'A user controlling their computer by voice said: "{instruction}". Which listed UI element{where} '
            "should be clicked or activated to do exactly that? Choose NONE if no listed element clearly matches — "
            "never guess an unrelated control.")


class Decider:
    def __init__(self, spec: ModelSpec, keys: KeyStore, transport: Transport,
                 min_confidence: float = MIN_CONFIDENCE) -> None:
        if spec.kind != "decider":
            raise ValueError(f"{spec.id} is not a decider")
        self.spec = spec
        self.keys = keys
        self.t = transport
        self.min_confidence = min_confidence

    def _headers(self) -> dict[str, str]:
        k = self.keys.get(self.spec.provider)
        if k is None:
            raise ProviderError(f"no {self.spec.provider} key")
        if self.spec.style == "gemini_decisions":
            return {"x-goog-api-key": k.reveal()}
        return {"authorization": f"Bearer {k.reveal()}"}

    def warm(self) -> float:
        return self.t.warm(self.spec.endpoint, self._headers())

    def build(self, instruction: str, cands: list[Candidate], win: GRect | None, app: str,
              frame: Frame | None) -> dict[str, Any]:
        instr = instructions_for(instruction, app)
        opts = build_options(cands, win, self.spec.max_choices)
        if self.spec.style == "gemini_decisions":
            blocks: list[dict[str, Any]] = []
            if frame is not None:
                blocks.append({"type": "image", "mime_type": "image/jpeg", "data": base64.b64encode(frame.jpeg).decode()})
            blocks.append({"type": "text", "text": instr})
            return {"model": self.spec.model, "input": blocks,
                    "questions": {"pick": {"type": "choice", "instructions": instr, "criteria": opts}}}
        content: list[dict[str, Any]] = []
        if frame is not None:
            content.append({"type": "input_image",
                            "image_url": "data:image/jpeg;base64," + base64.b64encode(frame.jpeg).decode()})
        content.append({"type": "input_text", "text": instr})
        return {"model": self.spec.model, "input": [{"role": "user", "content": content}],
                "questions": [{"type": "choice", "name": "pick", "instructions": instr,
                               "choices": [{"value": k, "description": v} for k, v in opts.items()]}]}

    def parse(self, data: dict[str, Any]) -> tuple[list[tuple[str, float]], int, int, int]:
        if self.spec.style == "gemini_decisions":
            ans = (data.get("answers") or {}).get("pick") or {}
            probs = ans.get("probabilities") or {}
            ranking = sorted(((str(k), float(v)) for k, v in probs.items()), key=lambda kv: -kv[1])
            if not ranking and ans.get("choice") is not None:
                ranking = [(str(ans["choice"]), float(ans.get("confidence") or 1.0))]
            u = data.get("usage") or {}
            inp = int(u.get("total_input_tokens") or u.get("input_tokens") or 0)
            return ranking, inp, 0, 0
        answers = data.get("answers") or []
        ans = next((a for a in answers if isinstance(a, dict) and a.get("name") == "pick"),
                   answers[0] if answers else {})
        if ans.get("type") == "refusal":
            raise ProviderError(f"{self.spec.id} refused")
        ranking = sorted(((str(p.get("value")), float(p.get("probability") or 0)) for p in ans.get("probabilities") or []
                          if isinstance(p, dict)), key=lambda kv: -kv[1])
        if not ranking and ans.get("choice") is not None:
            ranking = [(str(ans["choice"]), float(ans.get("confidence") or 1.0))]
        u = data.get("usage") or {}
        cached = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        return ranking, int(u.get("input_tokens") or 0), cached, int(u.get("output_tokens") or 0)

    def choose(self, instruction: str, cands: list[Candidate], win: GRect | None = None, app: str = "",
               frame: Frame | None = None) -> Choice:
        payload = self.build(instruction, cands, win, app, frame)
        data, ttfb, total = post_json_bounded(self.t, self.spec.endpoint, self._headers(), payload,
                                              stall_timeout(DECIDER_STALL_S))
        usage: Usage | None = None
        try:  # from here on the call was billed: every failure carries that (and the usage, when readable)
            ranking, inp, cached, out = self.parse(data)
            usage = Usage(self.spec.id, inp, out, cached, self.spec.price.usd(inp, cached, out), ttfb, total)
            return self._choice(ranking, usage, cands)
        except ProviderError as e:
            e.billed, e.usage = True, e.usage or usage
            raise
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise ProviderError(f"{self.spec.id}: malformed reply ({type(e).__name__}: {e})", usage=usage,
                                billed=True) from None

    def _choice(self, ranking: list[tuple[str, float]], usage: Usage, cands: list[Candidate]) -> Choice:
        if not ranking:
            raise ProviderError(f"{self.spec.id} returned no choice")
        top, conf = ranking[0]
        if top == NONE:
            return Choice(None, conf, ranking, usage)
        try:
            cid = int(top)
        except ValueError:
            raise ProviderError(f"{self.spec.id} chose unknown option {top!r}") from None
        if cid not in {c.id for c in cands}:
            raise ProviderError(f"{self.spec.id} chose id {cid} not in the candidate list")
        if conf < self.min_confidence:
            return Choice(None, conf, ranking, usage,
                          refused=f"low_confidence {conf:.2f} < {self.min_confidence:.2f}")
        return Choice(cid, conf, ranking, usage)
