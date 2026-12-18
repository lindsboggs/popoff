"""P5.2 Upfront complexity & visual-reasoning model router.

Keeps sub-400 ms Tier 0 / warm Tier 1 / fast-lanes untouched for simple clicks, OS actions, and straightforward
1-2 step commands. When the fast planner is Haiku, routes genuinely complex tasks directly to the frontier vision +
reasoning escalation model (``gpt-6.1-terra-priority`` when an OpenAI key is available, else ``claude-sonnet-5-5``)
on Round 1 instead of wasting a blind/weak Haiku round first. When the fast planner is already Terra (``terra`` or
``terra-priority``), keeps Round 1 on that Terra planner (never downgrading to Sonnet or bumping effort upfront) while
still returning ``prefer_vision`` and ``complex_workflow`` metadata:

* Code / config / error / log diagnosis (``"what's wrong with this..."``, ``"debug this traceback"``, ``"review this diff"``)
* Visual analysis, summarization, comparison, translation, or proofreading (``"summarize this"``, ``"compare these charts"``)
* Teaching walkthroughs of unfamiliar UIs (``"walk me through..."``, ``"teach me how to..."``, ``"guide me through..."``)
* Multi-app / multi-step chained workflows (``"copy ... from X, switch to Y, and ..."``, 2+ chained clauses)
* Rich multi-step editing / drafting (``"rewrite this paragraph"``, ``"refactor this function"``, ``"draft a detailed reply"``)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .llm import BrainModel

# Code / config / error / diagnostic reasoning
_DIAGNOSIS_RE = re.compile(
    r"\b(what(?:'s| is)\s+wrong|why\s+(?:is|does|did|won't|isn't|aren't)\b|"
    r"debug\b|diagnos(?:e|is)|troubleshoot|root\s+cause|stack\s*trace|traceback|"
    r"fix\s+(?:this|the)\s+(?:bug|error|issue|crash|config|code|warning|failure)|"
    r"explain\s+(?:this|the)\s+(?:error|code|config|diff|log|output|warning|bug|crash|file)|"
    r"review\s+(?:this|the)\s+(?:code|diff|pr|pull\s+request|config|patch))\b",
    re.I,
)

# Deep visual analysis, summarization, comparison, translation, proofreading
_ANALYSIS_RE = re.compile(
    r"\b(summari[sz]e|compar(?:e|ing|ison)|analy[sz]e|proofread|translat(?:e|ion)|"
    r"critique|evaluate|break\s+down|explain\s+(?:what(?:'s| is)\s+happening|this\s+(?:chart|graph|diagram|table|page|screen|article|email))|"
    r"describe\s+everything|what\s+do\s+all\s+(?:these|the)|read\s+and\s+(?:explain|summari[sz]e))\b",
    re.I,
)

# Multi-step teaching walkthroughs (not simple "where is the Save button?" single-element lookups)
_WALKTHROUGH_RE = re.compile(
    r"\b(walk\s+me\s+through|teach\s+me\s+how|guide\s+me\s+through|step[- ]by[- ]step|"
    r"how\s+(?:do|can|should)\s+i\s+(?:set\s+up|configure|fix|build|migrate|do\s+all))\b",
    re.I,
)

# Rich multi-step editing / drafting / refactoring
_RICH_EDIT_RE = re.compile(
    r"\b(rewrite|reformat|refactor|reorgani[sz]e|clean\s+up\s+this|draft\s+(?:a|an|the)\s+(?:email|message|reply|response|post|doc)|"
    r"compose\s+(?:a|an)\s+(?:email|message|reply)|fill\s+(?:out|in)\s+(?:this|the)\s+(?:form|application))\b",
    re.I,
)

# Chained multi-step clause connectors
_CHAIN_CONN_RE = re.compile(r"\b(and\s+then|then|after\s+that|afterwards|next|finally|and\s+also|wait\s+(?:until|for))\b", re.I)
_AND_RE = re.compile(r"\band\b", re.I)

# Simple 1–2 step imperatives that should ALWAYS stay on the fast model even if they contain one "and"
# (e.g., "new tab and search for X", "open Chrome and go to Twitch", "click X and type Y").
_SIMPLE_TWO_STEP_RE = re.compile(
    r"^\W*(?:(?:hey\s+)?pop\s*off\W+)?(?:please\s+)?(?:"
    r"new\s+tab\s+and\s+(?:search|go\s+to|open)\b|"
    r"(?:open|launch|switch\s+to|focus|go\s+to)\s+[\w .'-]{1,25}\s+and\s+(?:click|press|scroll|mute|unmute|pause|play|search|open|go\s+to)\b|"
    r"click\s+[\w .'-]{1,30}\s+and\s+(?:type|enter|press)\b|"
    r"(?:write|make)\s+that\s+[\w ]{1,25}\s+and\s+make\s+it\b)",
    re.I,
)

# Multi-app verbs ("copy ... from X and paste ... into Y", "move ... from X to Y")
_CROSS_APP_RE = re.compile(
    r"\b(?:copy|grab|take|pull|extract|compare|move)\b.{1,50}\b(?:from|in)\b.{1,40}\b(?:and|then|to|into)\b.{1,40}\b(?:paste|put|send|open|drop|compare)\b",
    re.I,
)


@dataclass(frozen=True)
class RouteDecision:
    model: BrainModel
    use_frontier: bool
    reason: str
    prefer_vision: bool = False  # attach screenshot/text on Round 1 when frontier needs to see the screen
    complex_workflow: bool = False  # unlock expanded dynamic round budget (P5.3)


def _distinct_apps_mentioned(text: str, ctx: Any) -> int:
    low = text.lower()
    seen: set[str] = set()
    windows = getattr(ctx, "windows", None) or ()
    for w in windows:
        cls = str(getattr(w, "cls", "") or "").lower().strip()
        leaf = cls.rsplit(".", 1)[-1]
        for token in (cls, leaf):
            if len(token) >= 4 and re.search(rf"\b{re.escape(token)}\b", low):
                seen.add(leaf or cls)
                break
    return len(seen)


def route_initial_model(
    text: str,
    ctx: Any,
    *,
    fast: BrainModel,
    frontier: BrainModel,
    ui_count: int | None = None,
) -> RouteDecision:
    """Choose whether Round 1 runs on ``fast`` or switches upfront to ``frontier``.

    When ``fast`` is already a Terra planner (``openai_responses_ws``), upfront turns always stay on ``fast``
    (never downgrading to Sonnet or bumping to medium effort upfront), while still setting ``prefer_vision`` and
    ``complex_workflow`` so complex turns get Round-1 screenshots and expanded round budgets.
    """
    raw = " ".join(text.split())
    if not raw:
        return RouteDecision(fast, False, "fast_default")

    can_switch_upfront = (
        frontier.id != fast.id
        and fast.provider != "openai_responses_ws"
    )

    def _hit(reason: str, *, prefer_vision: bool = False, complex_workflow: bool = True) -> RouteDecision:
        if can_switch_upfront:
            return RouteDecision(frontier, True, reason, prefer_vision=prefer_vision, complex_workflow=complex_workflow)
        return RouteDecision(fast, False, reason, prefer_vision=prefer_vision, complex_workflow=complex_workflow)

    # 1. Code / config / error diagnosis -> frontier with vision + text
    if _DIAGNOSIS_RE.search(raw):
        return _hit("diagnosis", prefer_vision=True, complex_workflow=True)

    # 2. Deep visual analysis / summarization / comparison / proofreading -> frontier with vision + text
    if _ANALYSIS_RE.search(raw):
        return _hit("visual_analysis", prefer_vision=True, complex_workflow=True)

    # 3. Teaching walkthroughs of unfamiliar UIs -> frontier with vision
    if _WALKTHROUGH_RE.search(raw):
        return _hit("teaching_walkthrough", prefer_vision=True, complex_workflow=True)

    # 4. Rich multi-step editing / drafting / form filling -> frontier with vision
    if _RICH_EDIT_RE.search(raw):
        return _hit("rich_editing", prefer_vision=True, complex_workflow=True)

    # 5. Cross-app copy/compare/transfer workflows -> frontier + expanded round budget
    if _CROSS_APP_RE.search(raw):
        return _hit("cross_app_workflow", prefer_vision=False, complex_workflow=True)

    # 6. Multi-app / multi-step chained workflows (excluding straightforward 2-step fast commands)
    if not _SIMPLE_TWO_STEP_RE.match(raw):
        chain_hits = len(_CHAIN_CONN_RE.findall(raw))
        and_hits = len(_AND_RE.findall(raw))
        apps_mentioned = _distinct_apps_mentioned(raw, ctx)
        words = len(raw.split())
        if apps_mentioned >= 2 and (chain_hits >= 1 or and_hits >= 1):
            return _hit("multi_app_chain", prefer_vision=False, complex_workflow=True)
        if chain_hits >= 2 or (chain_hits >= 1 and and_hits >= 1) or and_hits >= 2:
            return _hit("multi_step_chain", prefer_vision=False, complex_workflow=True)
        if words >= 18 and (chain_hits >= 1 or and_hits >= 1):
            return _hit("complex_instruction", prefer_vision=True, complex_workflow=True)

    # 7. Zero-AT-SPI unfamiliar canvas with a longer non-trivial request
    if ui_count == 0 and len(raw.split()) >= 10:
        return _hit("zero_atspi_complex", prefer_vision=True, complex_workflow=True)

    return RouteDecision(fast, False, "fast_default")


def is_complex_workflow(text: str, ctx: Any) -> bool:
    """True when an utterance warrants the expanded multi-step round budget (P5.3)."""
    raw = " ".join(text.split())
    if not raw:
        return False
    if _DIAGNOSIS_RE.search(raw) or _WALKTHROUGH_RE.search(raw) or _RICH_EDIT_RE.search(raw) or _CROSS_APP_RE.search(raw):
        return True
    if len(_CHAIN_CONN_RE.findall(raw)) >= 1 or len(_AND_RE.findall(raw)) >= 2:
        return True
    if _distinct_apps_mentioned(raw, ctx) >= 2:
        return True
    return False
