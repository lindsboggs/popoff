"""P5.1 Live streaming-partial turn-taking decision model.

Evaluates live streaming STT partials during speech (instead of waiting out a fixed 700 ms silence timer on every
command), classifying each partial into four actions:

* ``ACT_NOW`` — complete, unambiguous command (e.g., ``"switch to workspace 2"``, ``"click Save changes"``,
  ``"mute Discord"``, ``"scroll down"``): dispatch early (~200–300 ms beat instead of 700 ms silence) and suppress
  duplicate dispatch when STT later emits the matching final.
* ``START_CLAUSE`` — multi-step command whose first safe, reversible navigation/focus clause is already unambiguous
  while the user keeps talking (e.g., ``"open Chrome and..."``, ``"switch to the Twitch tab and..."``): speculatively
  execute ONLY that safe navigation/focus step (``focus_window``, ``launch_app``, ``workspace``, ``focus_monitor``,
  ``switch_tab`` — never destructive or mutating steps) and pass it into the final turn so it is not repeated.
* ``WAIT`` — mid-thought, hesitation, trailing preposition/conjunction, or incomplete fragment: wait cleanly for more
  speech or the normal silence window.
* ``IGNORE`` — clear background side-chatter not addressed to the computer: drop early without waking Haiku (and
  without unpausing human takeover).

Runs a zero-latency deterministic fast-check first (obvious Tier 0 commands, hesitations, and safe lead clauses), then
falls back to a fast (~200 ms) closed-set decision model (``gemini-decision-2`` or ``openai-luna-decisions`` using the
existing ``KeyStore`` + pooled ``Transport``). Any missing key, network error, or budget limit degrades cleanly to
``WAIT`` so the normal 700 ms end-of-speech path always works.
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from ..brain.fastlane import is_destructive_utterance, strip_fast_prefix
from ..core.types import FastPath, Usage
from ..models import registry
from ..models.creds import KeyStore, redact
from ..models.http import ProviderError, Transport, post_json_bounded, stall_timeout
from ..models.registry import ModelSpec

TURN_DECIDER_STALL_S = 3.0  # turn-taking is advisory: a stalled call falls back to waiting for the final

TurnAction = Literal["ACT_NOW", "START_CLAUSE", "WAIT", "IGNORE"]
Relation = Literal["STEER", "QUEUE", "IGNORE"]

# ONLY reversible navigation / focus / launch operations may ever execute speculatively on START_CLAUSE.
SAFE_SPECULATIVE_FAST: frozenset[str] = frozenset({
    "focus_window",
    "launch_app",
    "workspace",
    "focus_monitor",
    "switch_tab",
})

# Bare single-word imperatives that are frequently prefixes of a longer command ("mute... Discord",
# "maximize... Firefox", "pause... the video"): NEVER early-commit via ACT_NOW on a live partial!
_PREFIXABLE_SINGLE = frozenset({
    "mute", "unmute", "pause", "play", "undo", "redo", "fullscreen", "maximize", "maximise",
    "float", "unfloat", "split", "screenshot", "close", "open", "focus", "click", "scroll",
})

# Fast paths whose phrase is routinely the *prefix* of a longer, different command and whose effect is not idempotent:
# "open Chrome" -> "open Chrome settings" / "open Chrome extensions page" / "open calculator in the ultrawide" (an
# early launch spawns an extra window). A complete-looking partial for these never early-commits deterministically on
# a breath pause; the decision model judges completeness instead (lead clauses "open X and ..." still START_CLAUSE).
_NO_DETERMINISTIC_ACT_NOW: frozenset[str] = frozenset({"launch_app"})

# Minimum acoustic silence onset (ms) required before ACT_NOW may fire early while the mic gate is still active,
# preventing premature execution during natural mid-sentence breaths while still beating the 700 ms hangover timer.
ACT_NOW_MIN_QUIET_MS = 250

# Trailing words that strongly signal the speaker is mid-sentence (never ACT_NOW on these).
_TRAILING_INCOMPLETE = frozenset({
    "uh", "um", "uhh", "umm", "er", "err", "hmm", "hm",
    "and", "then", "or", "but", "so", "because", "if", "when", "while", "until", "before", "after",
    "the", "a", "an", "my", "this", "that", "these", "those", "some", "any",
    "to", "on", "in", "at", "for", "of", "from", "into", "onto", "with", "about", "by", "as",
    "is", "are", "was", "were", "be", "can", "could", "would", "should", "will", "please",
})

# Hesitation markers anywhere near the tail.
_HESITATION_TAIL_RE = re.compile(r"(?:\.\.\.|…|\b(?:uh+|um+|er+|hmm+)\b)\s*$", re.I)

# Open-ended free-form text-entry / message-sending commands where trailing words can change
# what gets typed or sent (e.g. "tell Alex in chat that the build is now working... great.").
# Never early-commit via ACT_NOW on a live partial — wait for the normal end-of-speech final.
_OPEN_ENDED_TEXT_RE = re.compile(
    r"(?:^\W*(?:(?:hey\s+)?pop[- ]?off\W+)?(?:(?:please|now|okay|ok|can\s+you|could\s+you|go\s+ahead\s+and)\s+)*"
    r"|\b(?:and|then)\s+(?:please\s+)?)"
    r"(?:tell|type|reply|respond|write|message|dm|text|send|say|ask|email|mail|comment|post|"
    r"compose|draft|dictate|search|google|fill\s+(?:in|out))\b",
    re.I,
)

# Split a multi-clause partial into (safe_lead_clause, remainder) on "and" / "then" / ", then".
_CLAUSE_SPLIT_RE = re.compile(r"^\s*(.+?)\s*(?:,\s*)?\b(and\s+then|and|then)\b(?:\s+(.*))?$", re.I)

# Direct imperative prefix: never drop as IGNORE on a partial.
_DIRECT_IMPERATIVE_RE = re.compile(
    r"^\W*(?:(?:hey\s+)?pop\s*off\W+)?(?:please\s+)?(click|double[- ]click|right[- ]click|middle[- ]click|"
    r"hover|drag|press|hit|scroll|type|open|launch|start|close|move|put|send|switch to|go to|focus|"
    r"pause|play|mute|unmute|fullscreen|maximize|float|split|toggle|show me|where(?:'s| is))\b",
    re.I,
)

# Minimum model confidence to act early on a partial (below this -> safe WAIT).
ACT_NOW_MIN_CONF = 0.72
START_CLAUSE_MIN_CONF = 0.65
IGNORE_MIN_CONF = 0.75
RELATION_MIN_CONF = 0.75  # Blueprint #1: below 0.75 STEER/IGNORE safely degrades to QUEUE
EST_DECISION_USD = 0.0005  # conservative reserve per closed-set decision call (actual is ~$0.000025)

_TURN_CRITERIA: dict[str, str] = {
    "ACT_NOW": "Complete, unambiguous desktop command ready to execute immediately.",
    "START_CLAUSE": (
        "Multi-step command where the first safe navigation/app-focus/tab/workspace clause is already "
        "complete while the user keeps speaking (e.g., 'open Chrome and...', 'switch to the Twitch tab and...')."
    ),
    "WAIT": (
        "Incomplete thought, hesitation ('uh', 'um', '...'), trailing verb/preposition, or mid-command fragment "
        "where more speech is expected before acting."
    ),
    "IGNORE": "Clear background side-chatter or conversation with another person not addressed to the computer.",
}

_RELATION_CRITERIA: dict[str, str] = {
    "STEER": (
        "Corrects, redirects, refines, adjusts, or replaces the currently running desktop task "
        "(e.g., 'no, the one below it', 'actually make it bigger', 'not that tab, the second one', "
        "'wait, send it to Sam instead', 'put it on the left monitor instead')."
    ),
    "QUEUE": (
        "An independent next desktop command to execute after the currently running task finishes "
        "(e.g., 'now open Slack', 'then mute Discord', 'and switch to workspace 3', 'also check my email')."
    ),
    "IGNORE": "Unrelated background side-chatter or conversation with another person not addressed to the computer.",
}

_SECRET_KV_RE = re.compile(
    r"(?i)\b(password|passwd|passphrase|passcode|pin|secret|token|api[-_ ]?key|cvv|ssn|master[-_ ]?key)"
    r"(\s*(?:is|=|:|to)\s*)(\S+)",
)


def _scrub_brief(text: object, limit: int) -> str:
    s = " ".join(str(text or "").split())
    if not s:
        return ""
    s = redact(s)
    s = _SECRET_KV_RE.sub(r"\1\2[REDACTED]", s)
    return s[:limit]


@dataclass(frozen=True)
class RunningTurnBrief:
    """Compact scrubbed snapshot of an actively running turn for mid-turn steering classification."""

    request: str
    recent_actions: tuple[str, ...] = ()
    current_action: str = ""
    queued_tail: tuple[str, ...] = ()
    turn_id: int | None = None
    active_app: str = ""

    def scrubbed(self) -> RunningTurnBrief:
        """Return a compact, secret-scrubbed copy suitable for a cloud decision prompt."""
        recent = tuple(self.recent_actions)[-2:]
        queued = tuple(self.queued_tail)[:2]
        return RunningTurnBrief(
            request=_scrub_brief(self.request, 200),
            recent_actions=tuple(s for s in (_scrub_brief(a, 100) for a in recent) if s),
            current_action=_scrub_brief(self.current_action, 120),
            queued_tail=tuple(s for s in (_scrub_brief(q, 100) for q in queued) if s),
            turn_id=self.turn_id,
            active_app=_scrub_brief(self.active_app, 60),
        )


@dataclass(frozen=True)
class RelationDecision:
    """Classification of a new utterance spoken while another turn is actively running."""

    relation: Relation
    confidence: float
    latency_ms: float = 0.0
    source: str = "model"  # model | fallback | disabled
    usd: float = 0.0


def format_relation_prompt(utterance: str, running_brief: RunningTurnBrief) -> str:
    """Build the compact, scrubbed prompt for mid-turn STEER / QUEUE / IGNORE classification."""
    brief = running_brief.scrubbed()
    utt = _scrub_brief(utterance, 240)
    lines = [
        "A voice desktop assistant is currently executing a running task and the user spoke again.",
        f'Running task: "{brief.request}"',
    ]
    if brief.active_app:
        lines.append(f"Active window: {brief.active_app}")
    if brief.recent_actions:
        lines.append("Verified actions completed so far: " + "; ".join(brief.recent_actions))
    if brief.current_action:
        lines.append(f"Current step in progress: {brief.current_action}")
    if brief.queued_tail:
        lines.append("Already queued next: " + "; ".join(brief.queued_tail))
    lines.append(f'New utterance: "{utt}"')
    lines.append(
        "Classify whether the new utterance STEERs (corrects, redirects, refines, or replaces) the running task, "
        "should QUEUE as an independent next task after it, or should be IGNOREd as unrelated background speech."
    )
    return "\n".join(lines)


MatchFastFn = Callable[[str], FastPath | None]
DecideFn = Callable[[str, str], tuple[TurnAction, float, Usage]]
RelateFn = Callable[[str, RunningTurnBrief], tuple[Relation, float, Usage]]


@dataclass(frozen=True)
class TurnDecision:
    action: TurnAction
    confidence: float
    clause: str = ""
    fast: FastPath | None = None
    source: str = "deterministic"  # deterministic | model | fallback
    latency_ms: float = 0.0
    usd: float = 0.0


# Sentence/clause punctuation stripped during transcript comparison while preserving meaningful literal
# punctuation: intra-token dots (1.5, example.org, app.py), paths (/), email (@), numeric signs (-5, 2026-12-17),
# and colons inside times/URLs (10:30, https://...). Word-joining hyphens (Pop-off, full-screen) still collapse.
_SENTENCE_PUNCT_RE = re.compile(
    r"(?:\.{2,}|…"
    r"|(?<!\w)\.+|\.(?!\w)"
    r"|:(?![\w/])"
    r"|-(?!\d)"
    r"|[,;!?\"()\[\]{}—–]"
    r")"
)


def normalize_turn_text(text: str) -> str:
    """Normalize transcript text for early-commit vs final deduplication while preserving literal punctuation."""
    s = " ".join(text.strip().lower().split())
    s = _SENTENCE_PUNCT_RE.sub(" ", s)
    return " ".join(s.split())


def compact_turn_text(text: str) -> str:
    """Compound-insensitive key ignoring case, sentence punctuation, word hyphens, and word-boundary spaces,
    while preserving meaningful literal punctuation (``1.5`` != ``15``, ``example.org`` != ``example-org``).

    Treats STT compound variations like ``"PopOff"`` / ``"Pop-off"`` / ``"Pop off"`` and
    ``"fullscreen"`` / ``"full-screen"`` / ``"full screen"`` as identical.
    """
    return "".join(normalize_turn_text(text).split())


def is_same_or_prefix_final(early_text: str, final_text: str) -> bool:
    """True when ``final_text`` is the same command already dispatched early (ignoring punctuation/case/compounds/fillers)."""
    a = normalize_turn_text(early_text)
    b = normalize_turn_text(final_text)
    if not a or not b:
        return False
    if a == b:
        return True
    ca = compact_turn_text(a)
    cb = compact_turn_text(b)
    if ca and ca == cb:
        return True
    # Minor trailing filler ("please", "now", "thanks", "thank") on the same command
    b_words = b.split()
    if len(b_words) >= 2 and b_words[-1] in ("please", "now", "thanks", "thank"):
        if compact_turn_text(" ".join(b_words[:-1])) == ca:
            return True
    return False


_ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
         "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}
_ORDINALS = {"first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th", "fifth": "5th", "sixth": "6th",
             "seventh": "7th", "eighth": "8th", "ninth": "9th", "tenth": "10th"}


def _numeric_key(text: str) -> str:
    """``compact_turn_text`` with spelled-out numbers as digits ("workspace three" == "workspace 3",
    "twenty-one" == "21", "second tab" == "2nd tab")."""
    words = normalize_turn_text(text).split()
    out: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in _TENS:
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if 1 <= _ONES.get(nxt, 0) <= 9:
                out.append(str(_TENS[w] + _ONES[nxt]))
                i += 2
                continue
            out.append(str(_TENS[w]))
        elif w in _ONES:
            out.append(str(_ONES[w]))
        else:
            out.append(_ORDINALS.get(w, w))
        i += 1
    return compact_turn_text(" ".join(out))


def is_trivial_revision(early_text: str, final_text: str) -> bool:
    """True when the final transcript only re-formats the early-committed one (punctuation, case, compounds, a
    trailing filler, or number words vs digits: "3" -> "three"), i.e. it is the same command; False for a genuine
    correction ("Rob run" -> "Roborun") that should replace a turn that has not acted yet."""
    if is_same_or_prefix_final(early_text, final_text):
        return True
    a, b = _numeric_key(early_text), _numeric_key(final_text)
    return bool(a) and a == b


def is_prefix_extended(early_text: str, final_text: str) -> bool:
    """True when ``final_text`` genuinely extends ``early_text`` on a word boundary (compound-insensitive).

    Equivalent utterances (including trailing courtesy fillers like ``"please"`` / ``"now"`` / ``"thanks"``)
    are NOT extensions and always return ``False``.
    """
    if is_same_or_prefix_final(early_text, final_text):
        return False
    ec = compact_turn_text(early_text)
    b_words = normalize_turn_text(final_text).split()
    if not ec or len(b_words) < 2:
        return False
    acc = ""
    for i in range(len(b_words) - 1):  # must leave at least 1 trailing word
        acc += compact_turn_text(b_words[i])
        if acc == ec:
            return True
        if len(acc) >= len(ec):
            return False
    return False


def is_open_ended_text_command(text: str) -> bool:
    """True for free-form text-entry / message-sending commands that must wait for end-of-speech final."""
    raw = " ".join(text.split())
    return bool(raw and _OPEN_ENDED_TEXT_RE.search(raw))


def extract_safe_lead_clause(text: str, match_fast: MatchFastFn | None) -> tuple[str, FastPath] | None:
    """If ``text`` starts with an unambiguous, safe, reversible navigation/focus clause followed by ``and``/``then``,
    return ``(clause_text, FastPath)``. Never returns destructive or mutating operations."""
    if match_fast is None:
        return None
    raw = " ".join(text.split())
    if not raw or "?" in raw:
        return None
    m = _CLAUSE_SPLIT_RE.match(raw)
    if m is None:
        return None
    lead = m.group(1).strip(" ,;:-")
    if not lead or is_destructive_utterance(lead):
        return None
    cleaned = strip_fast_prefix(lead)
    if not cleaned:
        return None
    try:
        fp = match_fast(cleaned)
    except Exception:  # noqa: BLE001
        return None
    if fp is None or fp.name not in SAFE_SPECULATIVE_FAST:
        return None
    return cleaned, fp


def _ends_incomplete(text: str) -> bool:
    raw = " ".join(text.split())
    if not raw:
        return True
    if _HESITATION_TAIL_RE.search(raw):
        return True
    words = re.findall(r"[a-z0-9']+", raw.lower())
    if not words:
        return True
    if words[-1] in _TRAILING_INCOMPLETE:
        return True
    return False


class TurnDecider:
    """Fast live-partial classifier for P5.1 streaming turn-taking."""

    def __init__(
        self,
        keys: KeyStore | None = None,
        transport: Transport | None = None,
        *,
        model_id: str = registry.DEFAULT_DECIDER,
        decide_fn: DecideFn | None = None,
        relate_fn: RelateFn | None = None,
        spend: Any = None,
        enabled: bool = True,
    ) -> None:
        self.keys = keys
        self.t = transport
        self.model_id = model_id
        self.spec: ModelSpec | None = registry.REGISTRY.get(model_id)
        self._decide_fn = decide_fn
        self._relate_fn = relate_fn
        self.spend = spend
        self.enabled = enabled

    def _headers(self, spec: ModelSpec) -> dict[str, str]:
        if self.keys is None:
            raise ProviderError(f"no {spec.provider} key")
        k = self.keys.get(spec.provider)
        if k is None:
            raise ProviderError(f"no {spec.provider} key")
        if spec.style == "gemini_decisions":
            return {"x-goog-api-key": k.reveal()}
        return {"authorization": f"Bearer {k.reveal()}"}

    def _post_choice(
        self,
        question_name: str,
        instr: str,
        criteria: dict[str, str],
    ) -> tuple[str, float, Usage]:
        if self.spec is None or self.t is None or self.keys is None:
            raise ProviderError("turn decider model unavailable")
        spec = self.spec
        if spec.style == "gemini_decisions":
            payload: dict[str, Any] = {
                "model": spec.model,
                "input": [{"type": "text", "text": instr}],
                "questions": {question_name: {"type": "choice", "instructions": instr, "criteria": criteria}},
            }
        else:
            payload = {
                "model": spec.model,
                "input": [{"role": "user", "content": [{"type": "input_text", "text": instr}]}],
                "questions": [{
                    "type": "choice", "name": question_name, "instructions": instr,
                    "choices": [{"value": k, "description": v} for k, v in criteria.items()],
                }],
            }
        data, ttfb, total = post_json_bounded(self.t, spec.endpoint, self._headers(spec), payload,
                                             stall_timeout(TURN_DECIDER_STALL_S))
        if spec.style == "gemini_decisions":
            ans = (data.get("answers") or {}).get(question_name) or {}
            probs = ans.get("probabilities") or {}
            ranking = sorted(((str(k), float(v)) for k, v in probs.items()), key=lambda kv: -kv[1])
            if not ranking and ans.get("choice") is not None:
                ranking = [(str(ans["choice"]), float(ans.get("confidence") or 1.0))]
            u = data.get("usage") or {}
            inp = int(u.get("total_input_tokens") or u.get("input_tokens") or 0)
            usage = Usage(spec.id, inp, 0, 0, spec.price.usd(inp, 0, 0), ttfb, total)
        else:
            answers = data.get("answers") or []
            ans = next((a for a in answers if isinstance(a, dict) and a.get("name") == question_name),
                       answers[0] if answers else {})
            if ans.get("type") == "refusal":
                raise ProviderError(f"{spec.id} refused")
            ranking = sorted(
                ((str(p.get("value")), float(p.get("probability") or 0.0))
                 for p in ans.get("probabilities") or [] if isinstance(p, dict)),
                key=lambda kv: -kv[1],
            )
            if not ranking and ans.get("choice") is not None:
                ranking = [(str(ans["choice"]), float(ans.get("confidence") or 1.0))]
            u = data.get("usage") or {}
            inp = int(u.get("input_tokens") or 0)
            cached = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
            out = int(u.get("output_tokens") or 0)
            usage = Usage(spec.id, inp, out, cached, spec.price.usd(inp, cached, out), ttfb, total)
        if not ranking:
            raise ProviderError(f"{spec.id} returned no {question_name} choice")
        top, conf = ranking[0]
        return top, conf, usage

    def _call_model(self, partial: str, active_app: str = "") -> tuple[TurnAction, float, Usage]:
        if self._decide_fn is not None:
            return self._decide_fn(partial, active_app)
        where = f" (active window: {active_app})" if active_app else ""
        instr = (
            f'Live partial voice transcript from a desktop voice assistant{where}: "{partial}"\n'
            "Classify whether the user has finished a command, finished a safe first navigation clause while "
            "continuing to speak, is still mid-thought, or is speaking side-chatter not addressed to the computer."
        )
        top, conf, usage = self._post_choice("turn", instr, _TURN_CRITERIA)
        if top not in ("ACT_NOW", "START_CLAUSE", "WAIT", "IGNORE"):
            return "WAIT", 0.0, usage
        return top, conf, usage  # type: ignore[return-value]

    def _call_relation_model(
        self,
        utterance: str,
        running_brief: RunningTurnBrief,
    ) -> tuple[Relation, float, Usage]:
        if self._relate_fn is not None:
            return self._relate_fn(utterance, running_brief)
        instr = format_relation_prompt(utterance, running_brief)
        top, conf, usage = self._post_choice("relation", instr, _RELATION_CRITERIA)
        if top not in ("STEER", "QUEUE", "IGNORE"):
            return "QUEUE", 0.0, usage
        return top, conf, usage  # type: ignore[return-value]

    def relate(
        self,
        utterance: str,
        running_brief: RunningTurnBrief,
        *,
        allow_model: bool = True,
    ) -> RelationDecision:
        """Classify a mid-turn utterance relative to an actively running turn (``STEER`` | ``QUEUE`` | ``IGNORE``).

        Never sits behind ``evaluate()``'s deterministic early-returns; falls back cleanly to ``"QUEUE"`` on
        disabled state, budget exhaustion, network/provider error, or low confidence (``< 0.75``).
        """
        t0 = time.perf_counter()
        if not self.enabled:
            return RelationDecision("QUEUE", 0.0, latency_ms=(time.perf_counter() - t0) * 1000, source="disabled")
        raw = " ".join(str(utterance or "").split())
        if not raw or not allow_model:
            return RelationDecision("QUEUE", 0.0, latency_ms=(time.perf_counter() - t0) * 1000, source="fallback")
        if self.spend is not None and getattr(self.spend, "exhausted", False):
            return RelationDecision("QUEUE", 0.0, latency_ms=(time.perf_counter() - t0) * 1000, source="fallback")

        brief = running_brief.scrubbed()
        held = 0.0
        if self.spend is not None:
            try:
                held = self.spend.reserve(EST_DECISION_USD, f"relate-{self.model_id}")
            except Exception:  # noqa: BLE001 - BudgetExceeded -> safe QUEUE fallback
                return RelationDecision("QUEUE", 0.0, latency_ms=(time.perf_counter() - t0) * 1000, source="fallback")
        try:
            rel, conf, usage = self._call_relation_model(raw, brief)
        except Exception:  # noqa: BLE001 - network / timeout / missing key -> safe QUEUE fallback
            if self.spend is not None and held > 0:
                self.spend.settle(held, 0.0, f"relate-{self.model_id}")
            return RelationDecision("QUEUE", 0.0, latency_ms=(time.perf_counter() - t0) * 1000, source="fallback")

        if self.spend is not None and held > 0:
            self.spend.settle(held, usage.usd, f"relate-{self.model_id}")
        lat_ms = (time.perf_counter() - t0) * 1000
        if rel not in ("STEER", "QUEUE", "IGNORE") or conf <= 0.0:
            return RelationDecision("QUEUE", 0.0, latency_ms=lat_ms, source="fallback", usd=usage.usd)
        if rel in ("STEER", "IGNORE") and conf < RELATION_MIN_CONF:
            return RelationDecision("QUEUE", conf, latency_ms=lat_ms, source="fallback", usd=usage.usd)
        return RelationDecision(rel, conf, latency_ms=lat_ms, source="model", usd=usage.usd)

    def evaluate(
        self,
        partial: str,
        *,
        match_fast: MatchFastFn | None = None,
        active_app: str = "",
        allow_model: bool = True,
        quiet_ms: float | None = None,
    ) -> TurnDecision:
        """Evaluate a live streaming STT partial synchronously (call via ``asyncio.to_thread`` from async code).

        ``quiet_ms``: consecutive sub-threshold silence currently observed by ``LoudnessGate`` (when live audio is
        flowing). ``ACT_NOW`` requires both a complete multi-word command (never bare prefixable single words like
        ``"mute"`` or ``"maximize"``) AND, when ``quiet_ms`` is known, at least ``ACT_NOW_MIN_QUIET_MS`` of silence
        onset so mid-sentence continuations (``"mute... Discord"``) never misfire early.
        """
        t0 = time.perf_counter()
        raw = " ".join(partial.split())
        if not self.enabled or not raw:
            return TurnDecision("WAIT", 1.0, source="deterministic")

        # 1. Zero-latency deterministic check for a complete, safe, reversible lead clause ("open Chrome and...").
        lead = extract_safe_lead_clause(raw, match_fast)
        if lead is not None:
            clause, fp = lead
            return TurnDecision(
                "START_CLAUSE", 0.95, clause=clause, fast=fp, source="deterministic",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        # 2. Obvious mid-thought hesitation / trailing preposition or conjunction -> WAIT (0 ms).
        if _ends_incomplete(raw):
            return TurnDecision("WAIT", 0.95, source="deterministic", latency_ms=(time.perf_counter() - t0) * 1000)

        # H1: Bare 1-word commands ("mute", "maximize", "pause", ...) are routinely extended into multi-word
        # commands ("mute... Discord", "maximize... Firefox"). Never early-dispatch single words on a partial!
        words = re.findall(r"[a-z0-9']+", raw.lower())
        if len(words) < 2:
            return TurnDecision("WAIT", 0.92, source="deterministic", latency_ms=(time.perf_counter() - t0) * 1000)

        # Open-ended free-form text-entry / message-sending commands ("tell ... that ...", "type ...",
        # "reply ...", "write ...", "message ...", "send ...") must wait for the normal end-of-speech final
        # instead of firing ACT_NOW mid-sentence (navigation/UI commands stay fast at ACT_NOW_MIN_QUIET_MS).
        if is_open_ended_text_command(raw):
            return TurnDecision("WAIT", 0.95, source="deterministic", latency_ms=(time.perf_counter() - t0) * 1000)

        speech_still_active = quiet_ms is not None and quiet_ms < ACT_NOW_MIN_QUIET_MS

        # 3. Complete, unambiguous multi-word non-destructive Tier 0 command -> ACT_NOW (only once speech pauses).
        if not speech_still_active and match_fast is not None and not is_destructive_utterance(raw):
            cleaned = strip_fast_prefix(raw)
            if cleaned is not None and len(cleaned.split()) >= 2:
                try:
                    fp = match_fast(cleaned)
                except Exception:  # noqa: BLE001
                    fp = None
                if fp is not None and fp.name not in _NO_DETERMINISTIC_ACT_NOW:
                    return TurnDecision(
                        "ACT_NOW", 0.96, clause=cleaned, fast=fp, source="deterministic",
                        latency_ms=(time.perf_counter() - t0) * 1000,
                    )

        # 4. Fast closed-set decision model (~200 ms) with spend cap and clean fallback to WAIT.
        if not allow_model:
            return TurnDecision("WAIT", 0.0, source="fallback", latency_ms=(time.perf_counter() - t0) * 1000)
        if self.spend is not None and getattr(self.spend, "exhausted", False):
            return TurnDecision("WAIT", 0.0, source="fallback", latency_ms=(time.perf_counter() - t0) * 1000)

        held = 0.0
        if self.spend is not None:
            try:
                held = self.spend.reserve(EST_DECISION_USD, f"turn-{self.model_id}")
            except Exception:  # noqa: BLE001 - BudgetExceeded -> degrade cleanly to WAIT
                return TurnDecision("WAIT", 0.0, source="fallback", latency_ms=(time.perf_counter() - t0) * 1000)
        try:
            action, conf, usage = self._call_model(raw, active_app)
        except Exception:  # noqa: BLE001 - network / missing key / timeout -> degrade to normal 700ms silence
            if self.spend is not None and held > 0:
                self.spend.settle(held, 0.0, f"turn-{self.model_id}")
            return TurnDecision("WAIT", 0.0, source="fallback", latency_ms=(time.perf_counter() - t0) * 1000)

        if self.spend is not None and held > 0:
            self.spend.settle(held, usage.usd, f"turn-{self.model_id}")
        lat_ms = (time.perf_counter() - t0) * 1000

        # Guardrails on model verdicts:
        if action == "ACT_NOW":
            if speech_still_active or conf < ACT_NOW_MIN_CONF or _ends_incomplete(raw) or len(words) < 2:
                return TurnDecision("WAIT", conf, source="model", latency_ms=lat_ms, usd=usage.usd)
            return TurnDecision("ACT_NOW", conf, source="model", latency_ms=lat_ms, usd=usage.usd)

        if action == "START_CLAUSE":
            # Never speculatively execute unless we can verify an exact safe reversible navigation/focus FastPath.
            if conf >= START_CLAUSE_MIN_CONF:
                lead2 = extract_safe_lead_clause(raw, match_fast)
                if lead2 is not None:
                    clause, fp = lead2
                    return TurnDecision("START_CLAUSE", conf, clause=clause, fast=fp, source="model",
                                        latency_ms=lat_ms, usd=usage.usd)
            return TurnDecision("WAIT", conf, source="model", latency_ms=lat_ms, usd=usage.usd)

        if action == "IGNORE":
            if conf < IGNORE_MIN_CONF or _DIRECT_IMPERATIVE_RE.match(raw):
                return TurnDecision("WAIT", conf, source="model", latency_ms=lat_ms, usd=usage.usd)
            return TurnDecision("IGNORE", conf, source="model", latency_ms=lat_ms, usd=usage.usd)

        return TurnDecision("WAIT", conf, source="model", latency_ms=lat_ms, usd=usage.usd)
