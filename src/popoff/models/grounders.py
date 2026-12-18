"""Cloud vision spatial grounders: instruction + cropped window frame -> target box (global coords) or not-found."""
from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..core.types import Frame, GPoint, GRect, Usage
from .creds import KeyStore
from .http import ProviderError, Transport, post_json_bounded, stall_timeout
from .registry import ModelSpec

GROUNDER_STALL_S = 8.0  # a ~0.6 s Tier-2 vision grounding that has sent nothing for this long is stalled

_BOX_HELP = {
    "box_2d_1000": '"box_2d": [ymin, xmin, ymax, xmax] normalized to 0-1000',
    "pixel_xyxy": '"box": [x0, y0, x1, y1] in pixels of this {w}x{h} image',
}

SYSTEM = ("You are the targeting engine of a voice-controlled desktop agent. You see a screenshot of ONE application "
          "window. Find the single on-screen UI element the user wants to click or interact with. Reply with ONLY "
          'JSON: {{"found": true, "label": "<short name of the element>", {box}, "confidence": <0..1>}} with a '
          'tight box around that one element. If the requested element is NOT visible in this screenshot, reply '
          '{{"found": false}} and never guess a box.')

GEMINI_SCHEMA = {"type": "object", "required": ["found"], "properties": {
    "found": {"type": "boolean"}, "label": {"type": "string"}, "confidence": {"type": "number"},
    # bounded: with unbounded integers + minimal thinking, flash-lite ran one coordinate on as
    # "1515053915151515..." until maxOutputTokens (36/88 calls in the first bake-off run)
    "box_2d": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000},
               "minItems": 4, "maxItems": 4}}}

# Anthropic structured output (``output_config.format``): constrained decoding emits ONLY this object, so the model can't
# think aloud before the box (live 2026-12-16: Haiku wrote 223 tokens of "Let's count..." prose -> 1720 ms instead of
# ~600 ms). Same keys ``Grounder._grounding`` parses; ``found: false`` stays the refusal path.
def anthropic_schema(coord: str) -> dict[str, Any]:
    box_key = "box_2d" if coord == "box_2d_1000" else "box"
    return {
        "type": "object", "additionalProperties": False, "required": ["found"],
        "properties": {
            "found": {"type": "boolean"},
            "label": {"type": "string"},
            box_key: {"type": "array", "items": {"type": "number"}},
            "confidence": {"type": "number"},
        },
    }


@dataclass
class Grounding:
    found: bool
    point: GPoint | None = None
    bbox: GRect | None = None
    label: str = ""
    confidence: float | None = None
    usage: Usage = field(default_factory=Usage)
    raw: str = ""
    refused: str = ""  # why a box the model did return is not acted on ("low_confidence 0.31")


def extract_json(text: str) -> Any:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i = t.find("{")
        if i >= 0:  # first complete object; ignores trailing junk (seen once from gpt-6-luna)
            try:
                return json.JSONDecoder().raw_decode(t[i:])[0]
            except json.JSONDecodeError:
                pass
    raise ProviderError(f"no JSON in model reply: {text[:160]!r}")


def parse_box(coord: str, data: dict[str, Any], frame: Frame) -> GRect | None:
    w, h = frame.img_w, frame.img_h
    if coord == "box_2d_1000":
        b = data.get("box_2d") or data.get("box")
        if isinstance(b, list) and len(b) == 1 and isinstance(b[0], list):
            b = b[0]
        if not (isinstance(b, list) and len(b) == 4):
            return None
        y0, x0, y1, x1 = (float(v) for v in b)
        x0, x1, y0, y1 = x0 * w / 1000, x1 * w / 1000, y0 * h / 1000, y1 * h / 1000
    else:
        b = data.get("box") or data.get("bbox") or data.get("box_2d")
        if not (isinstance(b, list) and len(b) == 4):
            return None
        x0, y0, x1, y1 = (float(v) for v in b)
    x0, x1 = sorted((max(0.0, min(w, x0)), max(0.0, min(w, x1))))
    y0, y1 = sorted((max(0.0, min(h, y0)), max(0.0, min(h, y1))))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return frame.rect_to_global(x0, y0, x1, y1)


# A box the model itself rates below this is a guess: refuse it (the step fails cleanly as "not found" and the planner
# re-plans) instead of clicking random coordinates. Correct Haiku 5.5 groundings on the bake-off corpus rate >= 0.8.
MIN_CONFIDENCE = 0.5


class Grounder:
    def __init__(self, spec: ModelSpec, keys: KeyStore, transport: Transport,
                 min_confidence: float = MIN_CONFIDENCE) -> None:
        if spec.kind != "grounder":
            raise ValueError(f"{spec.id} is not a grounder")
        self.spec = spec
        self.keys = keys
        self.t = transport
        self.min_confidence = min_confidence

    def _key(self) -> str:
        k = self.keys.get(self.spec.provider)
        if k is None:
            raise ProviderError(f"no {self.spec.provider} key")
        return k.reveal()

    def _headers(self) -> dict[str, str]:
        if self.spec.style == "gemini_generate":
            return {"x-goog-api-key": self._key()}
        if self.spec.style == "anthropic_messages":
            return {"x-api-key": self._key(), "anthropic-version": "2023-06-01"}
        return {"authorization": f"Bearer {self._key()}"}

    def warm(self) -> float:
        return self.t.warm(self.spec.endpoint, self._headers())

    def build(self, instruction: str, frame: Frame, *, zoomed: bool = False) -> dict[str, Any]:
        p = self.spec.params
        sys = SYSTEM.format(box=_BOX_HELP[self.spec.coord].format(w=frame.img_w, h=frame.img_h))
        user = f'The user said: "{instruction}". Find that element.'
        if zoomed:
            user += (
                ' This image is a zoomed-in native-resolution crop of the target region; '
                'return a tight box on the exact element, or {"found": false} if it is not present in this crop.'
            )
        b64 = base64.b64encode(frame.jpeg).decode()
        if self.spec.style == "gemini_generate":
            gen: dict[str, Any] = {"responseMimeType": "application/json", "responseJsonSchema": GEMINI_SCHEMA,
                                   "temperature": 0.0}
            gen.update({k: v for k, v in p.items() if k in ("thinkingConfig", "maxOutputTokens")})
            return {"systemInstruction": {"parts": [{"text": sys}]},
                    "contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "image/jpeg", "data": b64}},
                                                            {"text": user}]}],
                    "generationConfig": gen}
        if self.spec.style == "anthropic_messages":
            payload: dict[str, Any] = {
                "model": self.spec.model, "max_tokens": p.get("max_tokens", 300),
                "system": [{"type": "text", "text": sys}],
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                    {"type": "text", "text": user}]}]}
            if "thinking" in p:
                payload["thinking"] = p["thinking"]
            payload["output_config"] = {**(p.get("output_config") or {}),
                                        "format": {"type": "json_schema", "schema": anthropic_schema(self.spec.coord)}}
            return payload
        image: dict[str, Any] = {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"}
        if p.get("image_detail"):
            image["detail"] = p["image_detail"]
        payload = {"model": self.spec.model, "instructions": sys,
                   "input": [{"role": "user", "content": [image, {"type": "input_text", "text": user}]}],
                   "max_output_tokens": p.get("max_output_tokens", 300)}
        for k in ("reasoning", "store"):
            if k in p:
                payload[k] = p[k]
        return payload

    def parse(self, data: dict[str, Any]) -> tuple[str, int, int, int]:
        if self.spec.style == "gemini_generate":
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            text = "".join(x.get("text", "") for x in parts if isinstance(x, dict) and not x.get("thought"))
            um = data.get("usageMetadata") or {}
            out = int(um.get("candidatesTokenCount") or 0) + int(um.get("thoughtsTokenCount") or 0)
            return text, int(um.get("promptTokenCount") or 0), int(um.get("cachedContentTokenCount") or 0), out
        if self.spec.style == "anthropic_messages":
            text = "".join(b.get("text", "") for b in data.get("content") or []
                           if isinstance(b, dict) and b.get("type") == "text")
            u = data.get("usage") or {}
            cached = int(u.get("cache_read_input_tokens") or 0)
            inp = int(u.get("input_tokens") or 0) + cached + int(u.get("cache_creation_input_tokens") or 0)
            return text, inp, cached, int(u.get("output_tokens") or 0)
        texts: list[str] = []
        for item in data.get("output") or []:
            if isinstance(item, dict) and item.get("type") == "message":
                texts += [c.get("text", "") for c in item.get("content") or []
                          if isinstance(c, dict) and c.get("type") == "output_text"]
        u = data.get("usage") or {}
        cached = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        return "".join(texts), int(u.get("input_tokens") or 0), cached, int(u.get("output_tokens") or 0)

    def locate(self, instruction: str, frame: Frame, *, zoomed: bool = False) -> Grounding:
        data, ttfb, total = post_json_bounded(self.t, self.spec.endpoint, self._headers(),
                                              self.build(instruction, frame, zoomed=zoomed),
                                              stall_timeout(GROUNDER_STALL_S))
        usage: Usage | None = None
        try:  # from here on the call was billed: every failure carries that (and the usage, when readable)
            text, inp, cached, out = self.parse(data)
            usage = Usage(self.spec.id, inp, out, cached, self.spec.price.usd(inp, cached, out), ttfb, total)
            return self._grounding(text, usage, frame)
        except ProviderError as e:
            e.billed, e.usage = True, e.usage or usage
            raise
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as e:
            raise ProviderError(f"{self.spec.id}: malformed reply ({type(e).__name__}: {e})", usage=usage,
                                billed=True) from None

    def _grounding(self, text: str, usage: Usage, frame: Frame) -> Grounding:
        obj = extract_json(text)
        if not isinstance(obj, dict):
            raise ProviderError(f"{self.spec.id}: reply is not a JSON object: {text[:120]!r}")
        conf = obj.get("confidence")
        conf_f = float(conf) if isinstance(conf, (int, float)) else None
        if obj.get("found") is False:
            return Grounding(False, confidence=conf_f, usage=usage, raw=text[:300])
        box = parse_box(self.spec.coord, obj, frame)
        if box is None:
            return Grounding(False, usage=usage, raw=text[:300])
        label = str(obj.get("label") or "")
        if conf_f is not None and conf_f < self.min_confidence:
            return Grounding(False, None, box, label, conf_f, usage, text[:300],
                             refused=f"low_confidence {conf_f:.2f} < {self.min_confidence:.2f}")
        return Grounding(True, box.center, box, label, conf_f, usage, text[:300])
