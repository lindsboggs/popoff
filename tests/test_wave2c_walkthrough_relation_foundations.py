"""Wave 2C regression & contract tests:
1. Blueprint #1 — Contextual Mid-Turn Relation Classifier (voice/turn_decider.py)
2. Blueprint #3 — Pure Walkthrough State Module (brain/walkthrough.py)
3. Perception Upgrades (brain/perceive.py)
4. Plan & Schema Upgrades (brain/plan.py, brain/llm.py)
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from popoff.brain.llm import HAIKU, SYSTEM, TERRA_PRIORITY, BrainLLM, IncrementalPlanParser
from popoff.brain.perceive import COMPACT_UI_LIMIT, compact_ui, screen_need
from popoff.brain.plan import (
    FAST,
    PLAN_SCHEMA,
    SESSION_ACTIONS,
    STEP_SCHEMA,
    ConfirmReply,
    PlanError,
    Step,
    confirm_correction,
    confirm_reply,
    needs_confirm,
    parse_confirm_reply,
    parse_plan,
    resolve_type_mode,
    wants_append,
    weak_yes,
)
from popoff.brain.walkthrough import (
    WALKTHROUGH_CHECKLIST_ID,
    WALKTHROUGH_IDLE_TIMEOUT_S,
    WalkthroughItem,
    apply_checks,
    checklist_items_payload,
    context_line,
    is_expired,
    matches_anchor,
    normalize,
    overlay_ids,
    start_walkthrough,
    touch,
    with_highlight,
)
from popoff.core.types import Candidate, GRect, Usage
from popoff.models.creds import Secret
from popoff.models.http import ProviderError
from popoff.voice.turn_decider import (
    RELATION_MIN_CONF,
    RelationDecision,
    RunningTurnBrief,
    TurnDecider,
    format_relation_prompt,
)


# ── Helpers ──


class _FakeKeys:
    def __init__(self, providers: tuple[str, ...] = ("google", "openai", "anthropic")) -> None:
        self._providers = set(providers)

    def get(self, provider: str) -> Secret | None:
        if provider not in self._providers:
            return None
        return Secret(f"sk-test-{provider}-1234567890abcdef", provider)


class _FakeTransport:
    def __init__(self, reply: dict[str, Any] | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: Any = None):
        self.calls.append((url, headers, payload))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply, 35.0, 120.0


class _FakeSpend:
    def __init__(self, *, exhausted: bool = False, fail_reserve: bool = False) -> None:
        self.exhausted = exhausted
        self.fail_reserve = fail_reserve
        self.reserved: list[tuple[float, str]] = []
        self.settled: list[tuple[float, float, str]] = []

    def reserve(self, usd: float, label: str) -> float:
        if self.fail_reserve or self.exhausted:
            raise RuntimeError("budget exceeded")
        self.reserved.append((usd, label))
        return usd

    def settle(self, held: float, actual: float, label: str) -> None:
        self.settled.append((held, actual, label))


def _count_optional_params(schema: dict[str, Any]) -> int:
    total = 0
    if isinstance(schema, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            req = set(schema.get("required") or ())
            total += sum(1 for k in props if k not in req)
            for v in props.values():
                total += _count_optional_params(v)
        if isinstance(schema.get("items"), dict):
            total += _count_optional_params(schema["items"])
    return total


# ══════════════════════════════════════════════════════════════════════════════
# 1. Blueprint #1 — Contextual Mid-Turn Relation Classifier
# ══════════════════════════════════════════════════════════════════════════════


def test_running_turn_brief_scrubs_secrets_and_caps_history() -> None:
    secret = Secret("AIzaSySuperSecretValue999999999", "google")
    brief = RunningTurnBrief(
        request=f"   sign in with password=hunter2 and key {secret.reveal()}   ",
        recent_actions=("action 1", "action 2", "action 3 with token: abcd1234"),
        current_action="typing   in   dialog   with   api_key=xyz987",
        queued_tail=("queued 1", "queued 2", "queued 3"),
        turn_id=7,
        active_app="  google-chrome  ",
    )
    prompt = format_relation_prompt("no, the one below it", brief)
    assert "hunter2" not in prompt
    assert "AIzaSySuperSecretValue999999999" not in prompt
    assert "abcd1234" not in prompt
    assert "xyz987" not in prompt
    assert "[REDACTED]" in prompt
    # Only last 2 verified actions and first 2 queued items appear
    assert "action 1" not in prompt
    assert "action 2" in prompt and "action 3" in prompt
    assert "queued 1" in prompt and "queued 2" in prompt and "queued 3" not in prompt
    assert 'New utterance: "no, the one below it"' in prompt
    assert "Active window: google-chrome" in prompt
    assert "Current step in progress:" in prompt


def test_relate_uses_gemini_decision_2_wire_and_settles_spend() -> None:
    tr = _FakeTransport({
        "answers": {"relation": {"probabilities": {"STEER": 0.91, "QUEUE": 0.07, "IGNORE": 0.02}}},
        "usage": {"total_input_tokens": 210},
    })
    spend = _FakeSpend()
    td = TurnDecider(_FakeKeys(), tr, spend=spend)  # type: ignore[arg-type]
    brief = RunningTurnBrief(
        request="click the blue link",
        recent_actions=("focus_window discord",),
        current_action="click 'blue link'",
    )
    dec = td.relate("no, the one below it", brief)
    assert isinstance(dec, RelationDecision)
    assert dec.relation == "STEER"
    assert dec.confidence == pytest.approx(0.91)
    assert dec.source == "model"
    assert dec.usd == pytest.approx(210 * 0.10 / 1e6)
    assert dec.latency_ms >= 0.0
    assert len(tr.calls) == 1
    url, headers, payload = tr.calls[0]
    assert url.endswith("/v1beta/decisions") and "x-goog-api-key" in headers
    assert payload["model"] == "gemini-decision-2"
    assert set(payload["questions"]["relation"]["criteria"].keys()) == {"STEER", "QUEUE", "IGNORE"}
    assert len(spend.reserved) == 1 and len(spend.settled) == 1
    assert spend.settled[0][1] == pytest.approx(dec.usd)


def test_relate_supports_openai_decisions_wire_and_choice_fallback() -> None:
    tr = _FakeTransport({
        "answers": [{"name": "relation", "choice": "IGNORE", "confidence": 0.88}],
        "usage": {"input_tokens": 150, "output_tokens": 4, "input_tokens_details": {"cached_tokens": 0}},
    })
    td = TurnDecider(_FakeKeys(), tr, model_id="openai-luna-decisions")  # type: ignore[arg-type]
    dec = td.relate("yeah I'll grab coffee in five", RunningTurnBrief("open Chrome"))
    assert dec.relation == "IGNORE"
    assert dec.confidence == pytest.approx(0.88)
    assert dec.source == "model"
    choices = [c["value"] for c in tr.calls[0][2]["questions"][0]["choices"]]
    assert choices == ["STEER", "QUEUE", "IGNORE"]


def test_relate_confidence_threshold_and_never_sits_behind_evaluate_early_returns() -> None:
    seen: list[str] = []

    def _make(rel: str, conf: float) -> TurnDecider:
        def _fn(utt: str, _brief: RunningTurnBrief):
            seen.append(utt)
            return rel, conf, Usage("gemini-decision-2", 100, 0, 0, 0.00001)  # type: ignore[return-value]
        return TurnDecider(relate_fn=_fn)

    brief = RunningTurnBrief("draw a box", ("click 'Rectangle'",), "drag on canvas")

    # Threshold boundary: 0.75 accepts STEER/IGNORE; 0.74 degrades safely to QUEUE
    assert RELATION_MIN_CONF == pytest.approx(0.75)
    d_steer_ok = _make("STEER", 0.75).relate("bigger", brief)
    assert d_steer_ok.relation == "STEER" and d_steer_ok.source == "model"
    d_steer_low = _make("STEER", 0.749).relate("bigger", brief)
    assert d_steer_low.relation == "QUEUE" and d_steer_low.source == "fallback"
    assert d_steer_low.confidence == pytest.approx(0.749) and d_steer_low.usd > 0

    d_ign_ok = _make("IGNORE", 0.75).relate("dinner is ready", brief)
    assert d_ign_ok.relation == "IGNORE" and d_ign_ok.source == "model"
    d_ign_low = _make("IGNORE", 0.74).relate("dinner is ready", brief)
    assert d_ign_low.relation == "QUEUE" and d_ign_low.source == "fallback"

    # QUEUE returned directly by model stays source="model" even at moderate confidence
    d_q = _make("QUEUE", 0.60).relate("now open Slack", brief)
    assert d_q.relation == "QUEUE" and d_q.source == "model"

    # One-word, hesitation, and open-ended text utterances that evaluate() returns WAIT for still reach relate_fn!
    for tricky in ("bigger", "actually the", "tell Bob I will be late"):
        seen.clear()
        d = _make("STEER", 0.90).relate(tricky, brief)
        assert seen == [tricky] and d.relation == "STEER"


def test_relate_error_timeout_disabled_and_budget_fallback_to_queue() -> None:
    brief = RunningTurnBrief("open Chrome settings")

    # Disabled
    tr_unused = _FakeTransport({"answers": {"relation": {"probabilities": {"STEER": 0.99}}}})
    dec_dis = TurnDecider(_FakeKeys(), tr_unused, enabled=False).relate("no, Firefox", brief)  # type: ignore[arg-type]
    assert dec_dis.relation == "QUEUE" and dec_dis.source == "disabled" and not tr_unused.calls

    # Timeout / ProviderError settles spend reserve to 0.0
    spend = _FakeSpend()
    tr_err = _FakeTransport(ProviderError("timeout", kind="timeout"))
    dec_err = TurnDecider(_FakeKeys(), tr_err, spend=spend).relate("no, Firefox", brief)  # type: ignore[arg-type]
    assert dec_err.relation == "QUEUE" and dec_err.source == "fallback" and dec_err.usd == 0.0
    assert len(spend.reserved) == 1 and spend.settled == [(spend.reserved[0][0], 0.0, "relate-gemini-decision-2")]

    # Exhausted budget skips model call
    tr_ok = _FakeTransport({"answers": {"relation": {"probabilities": {"STEER": 0.99}}}})
    dec_cap = TurnDecider(_FakeKeys(), tr_ok, spend=_FakeSpend(exhausted=True)).relate("no, Firefox", brief)  # type: ignore[arg-type]
    assert dec_cap.relation == "QUEUE" and dec_cap.source == "fallback" and not tr_ok.calls

    # Missing transport/keys -> clean QUEUE fallback
    dec_no_cfg = TurnDecider().relate("no, Firefox", brief)
    assert dec_no_cfg.relation == "QUEUE" and dec_no_cfg.source == "fallback"


@pytest.mark.parametrize("utterance,brief,model_probs,expected_rel,expected_src", [
    ("no, the one below it", RunningTurnBrief("click the link", ("scroll down",), "click link"),
     {"STEER": 0.93, "QUEUE": 0.05, "IGNORE": 0.02}, "STEER", "model"),
    ("actually make it bigger", RunningTurnBrief("draw a circle", (), "drag canvas"),
     {"STEER": 0.89, "QUEUE": 0.09, "IGNORE": 0.02}, "STEER", "model"),
    ("not that tab, the second one", RunningTurnBrief("switch to docs tab", (), "switch_tab docs"),
     {"STEER": 0.95, "QUEUE": 0.04, "IGNORE": 0.01}, "STEER", "model"),
    ("wait, send it to Sam instead", RunningTurnBrief("message Bob hello", ("focus discord",), "type hello"),
     {"STEER": 0.92, "QUEUE": 0.06, "IGNORE": 0.02}, "STEER", "model"),
    ("now open Slack", RunningTurnBrief("click Save changes", (), "click Save"),
     {"QUEUE": 0.94, "STEER": 0.04, "IGNORE": 0.02}, "QUEUE", "model"),
    ("then mute Discord", RunningTurnBrief("switch to workspace 2", ("workspace 2",), ""),
     {"QUEUE": 0.91, "STEER": 0.07, "IGNORE": 0.02}, "QUEUE", "model"),
    ("also check my email", RunningTurnBrief("open calculator", (), "launch_app calculator"),
     {"QUEUE": 0.88, "STEER": 0.08, "IGNORE": 0.04}, "QUEUE", "model"),
    ("yeah I'll be right down", RunningTurnBrief("open settings", (), "click Settings"),
     {"IGNORE": 0.96, "QUEUE": 0.03, "STEER": 0.01}, "IGNORE", "model"),
    ("hey did you feed the dog", RunningTurnBrief("summarize this page", (), "look"),
     {"IGNORE": 0.92, "QUEUE": 0.06, "STEER": 0.02}, "IGNORE", "model"),
    ("maybe the other one", RunningTurnBrief("click Submit", (), "click Submit"),
     {"STEER": 0.62, "QUEUE": 0.30, "IGNORE": 0.08}, "QUEUE", "fallback"),
    ("hmm okay", RunningTurnBrief("open Chrome", (), "launch_app chrome"),
     {"IGNORE": 0.68, "QUEUE": 0.25, "STEER": 0.07}, "QUEUE", "fallback"),
    ("do that next", RunningTurnBrief("export file", (), "click Export"),
     {"BOGUS": 0.99}, "QUEUE", "fallback"),
])
def test_relate_labeled_offline_corpus(
    utterance: str,
    brief: RunningTurnBrief,
    model_probs: dict[str, float],
    expected_rel: str,
    expected_src: str,
) -> None:
    tr = _FakeTransport({"answers": {"relation": {"probabilities": model_probs}}, "usage": {"total_input_tokens": 90}})
    td = TurnDecider(_FakeKeys(), tr)  # type: ignore[arg-type]
    dec = td.relate(utterance, brief)
    assert dec.relation == expected_rel
    assert dec.source == expected_src
    # Prompt always includes running request and new utterance
    sent_text = tr.calls[0][2]["input"][0]["text"]
    assert brief.request in sent_text and utterance in sent_text


# ══════════════════════════════════════════════════════════════════════════════
# 2. Blueprint #3 — Pure Walkthrough State Module
# ══════════════════════════════════════════════════════════════════════════════


def test_walkthrough_start_marks_step_1_active_and_distinct_id() -> None:
    wt = start_walkthrough(
        "Turn on dark mode",
        ["Open Appearance", "Pick Dark style", "Close settings"],
        anchor_window="0xabc123",
        highlight_id="popoff-step-1",
        now=100.0,
    )
    assert wt.revision == 1
    assert wt.checklist_id == WALKTHROUGH_CHECKLIST_ID
    assert wt.checklist_id != "checklist"
    assert wt.cursor == 0
    assert not wt.completed
    assert [it.status for it in wt.items] == ["active", "pending", "pending"]
    assert wt.current_item == WalkthroughItem("item-1", "Open Appearance", "active")
    assert checklist_items_payload(wt)[0] == {"id": "item-1", "text": "Open Appearance", "status": "active"}
    assert overlay_ids(wt) == (WALKTHROUGH_CHECKLIST_ID, "popoff-step-1")
    with pytest.raises(ValueError):
        start_walkthrough("Empty", ["   ", ""])


def test_walkthrough_normalize_single_active_and_completion_detection() -> None:
    wt = start_walkthrough("Guide", ["Step A", "Step B", "Step C"], now=10.0)
    # Force an inconsistent multi-active state and verify normalize keeps only the first unfinished active
    broken = wt.__class__(
        id=wt.id, revision=wt.revision, goal=wt.goal, anchor_window=wt.anchor_window,
        checklist_id=wt.checklist_id,
        items=(
            WalkthroughItem("item-1", "Step A", "done"),
            WalkthroughItem("item-2", "Step B", "active"),
            WalkthroughItem("item-3", "Step C", "active"),
        ),
        cursor=0, highlight_id="", last_touch=10.0,
    )
    fixed = normalize(broken, now=15.0)
    assert fixed.cursor == 1
    assert [it.status for it in fixed.items] == ["done", "active", "pending"]
    assert fixed.revision == wt.revision + 1
    assert not fixed.completed

    # Calling normalize on an already-normalized walkthrough is a no-op (no revision bump)
    same = normalize(fixed)
    assert same is fixed

    # Failed step is not treated as completed
    with_fail = wt.__class__(
        id=wt.id, revision=2, goal=wt.goal, anchor_window="", checklist_id=wt.checklist_id,
        items=(
            WalkthroughItem("item-1", "Step A", "done"),
            WalkthroughItem("item-2", "Step B", "failed"),
        ),
        cursor=0, highlight_id="", last_touch=10.0,
    )
    norm_fail = normalize(with_fail)
    assert not norm_fail.completed
    assert norm_fail.cursor == 2
    assert norm_fail.current_item is None


def test_walkthrough_apply_checks_advances_cursor_and_detects_done() -> None:
    wt = start_walkthrough("Setup VPN", ["Open Network", "Enable VPN", "Verify IP"], anchor_window="0x99", now=50.0)
    wt2, changed = apply_checks(wt, [("1", "done")], now=60.0, highlight_id="popoff-step-2")
    assert wt2.revision == 2
    assert wt2.cursor == 1
    assert wt2.highlight_id == "popoff-step-2"
    assert [it.status for it in wt2.items] == ["done", "active", "pending"]
    assert [(c.id, c.status) for c in changed] == [("item-1", "done"), ("item-2", "active")]

    # Accepts Step("check") objects, "Step N" / "step #N" numeric refs, and substring matching, plus skipped completion
    wt_step_ref, changed_step = apply_checks(wt2, [("Step 2", "done")], now=65.0)
    assert wt_step_ref.items[1].status == "done" and wt_step_ref.items[2].status == "active"
    assert [(c.id, c.status) for c in changed_step] == [("item-2", "done"), ("item-3", "active")]
    wt_step_hash, _ = apply_checks(wt2, [("step #2", "skipped")], now=66.0)
    assert wt_step_hash.items[1].status == "skipped" and wt_step_hash.items[2].status == "active"

    wt3, changed2 = apply_checks(
        wt2,
        [Step("check", target="Enable VPN", status="skipped"), ("item-3", "done")],
        now=75.0,
        highlight_id="",
    )
    assert wt3.completed is True
    assert wt3.cursor == 3
    assert wt3.current_item is None
    assert [it.status for it in wt3.items] == ["done", "skipped", "done"]
    assert {(c.id, c.status) for c in changed2} == {("item-2", "skipped"), ("item-3", "done")}
    assert overlay_ids(wt3) == (WALKTHROUGH_CHECKLIST_ID,)

    # Context line is single-line and summarizes state cleanly
    line2 = context_line(wt2)
    assert "\n" not in line2
    assert "Walkthrough (" in line2 and "step 2/3" in line2 and "2. Enable VPN [active]" in line2
    line3 = context_line(wt3)
    assert "completed 3/3" in line3


def test_walkthrough_expiry_anchor_matching_and_highlight_helpers() -> None:
    wt = start_walkthrough("Guide", ["First", "Second"], anchor_window="0xAbCd", now=1000.0)
    assert WALKTHROUGH_IDLE_TIMEOUT_S == 300.0
    assert not is_expired(wt, now=1299.9)
    assert is_expired(wt, now=1300.0)
    refreshed = touch(wt, now=1250.0)
    assert not is_expired(refreshed, now=1500.0)
    assert refreshed.revision == wt.revision

    wt_hl = with_highlight(wt, "popoff-ring-9", now=1010.0)
    assert wt_hl.highlight_id == "popoff-ring-9" and wt_hl.revision == wt.revision + 1
    assert overlay_ids(wt_hl) == (WALKTHROUGH_CHECKLIST_ID, "popoff-ring-9")

    assert matches_anchor(wt, "0xabcd")
    assert matches_anchor(wt, SimpleNamespace(address="0xABCD"))
    assert not matches_anchor(wt, "0x9999")
    assert not matches_anchor(wt, None)
    unanchored = start_walkthrough("Guide", ["First"], anchor_window="", now=1000.0)
    assert matches_anchor(unanchored, "0x9999")
    assert matches_anchor(unanchored, None)


# ══════════════════════════════════════════════════════════════════════════════
# 3. Perception Upgrades (brain/perceive.py)
# ══════════════════════════════════════════════════════════════════════════════


def test_round2_visual_context_on_busy_apps_keeps_round1_light() -> None:
    # Simple Round 1 stays light even on a busy 120-control app
    r1 = screen_need("click Compose", rnd=1, ui_count=120)
    assert not r1.image and not r1.text and not r1.fresh

    # Round 2 with >60 controls attaches a screenshot (without forcing layers)
    r2_busy = screen_need("click Send", rnd=2, ui_count=COMPACT_UI_LIMIT + 15)
    assert r2_busy.fresh and r2_busy.image and not r2_busy.layers
    assert "ui_truncated" in r2_busy.reasons

    # Round 2 after interactive Round 1 step (even before ui_count is known) attaches screenshot
    r2_dialog = screen_need("reply hello", rnd=2, results=["click 'Compose': ok (settle=changed)"])
    assert r2_dialog.fresh and r2_dialog.image and not r2_dialog.layers
    assert "round2_visual" in r2_dialog.reasons

    # compact_ui lifts dialog/composer controls above generic browser chrome when >60 controls exist
    chrome = [Candidate(i, "push button", f"Tab {i}", GRect(i * 10, 10, 30, 20), context="Toolbar")
              for i in range(65)]
    dlg_btn = Candidate(99, "push button", "Send", GRect(800, 900, 60, 30), context="Compose dialog")
    lines = compact_ui([*chrome, dlg_btn], limit=60)
    assert any("#99 push button 'Send'" in line for line in lines)


def test_multi_window_and_multi_monitor_comparison_detection() -> None:
    n_win = screen_need("Compare these two windows")
    assert n_win.image and n_win.text and n_win.scope == "desktop"
    assert "multi_target" in n_win.reasons

    n_mon = screen_need("Compare left and right monitor")
    assert n_mon.image and n_mon.text and n_mon.scope == "desktop"
    assert n_mon.monitors == ["left", "right"]
    assert "multi_target" in n_mon.reasons

    n_dp = screen_need("Compare DP-1 and DP-2")
    assert n_dp.image and n_dp.text and n_dp.scope == "desktop"
    assert n_dp.monitors == ["DP-1", "DP-2"]

    n_diff = screen_need("What's the difference between these two windows?")
    assert n_diff.image and n_diff.text and n_diff.scope == "desktop"

    # Single-monitor requests keep scope="monitor"
    n_one = screen_need("what's on my left monitor?")
    assert n_one.scope == "monitor" and n_one.monitor == "left monitor"


def test_clipboard_selection_screen_refs_and_bare_count_and_walkthrough_vision() -> None:
    # Pure clipboard/selection stay light
    assert not screen_need("summarize what I copied to the clipboard").image
    assert not screen_need("translate the selected text").image

    # Screen-referencing clipboard/selection queries KEEP visual + text perception
    for q in (
        "compare what I copied with this page",
        "does the clipboard match the current tab?",
        "explain the highlighted text in context",
        "is what I selected in this table?",
        "what's below the selected text?",
    ):
        n = screen_need(q)
        assert n.image and n.text and (n.clipboard or n.selection), f"{q!r} dropped screen perception: {n}"

    # Bare "Count ..." queries request image + text perception
    for q in ("Count the tabs", "Count how many errors are shown", "Count the unread emails"):
        n = screen_need(q)
        assert n.image and n.text, f"{q!r} missed visual/text perception: {n}"

    # Walkthrough active forces fresh 1280px vision even on terse follow-ups or clipboard/clock phrases
    for utt in ("okay next", "done with step 1", "what time is it?", "what's on my clipboard?"):
        n = screen_need(utt, walkthrough_active=True)
        assert n.fresh and n.image and n.text and "walkthrough" in n.reasons


# ══════════════════════════════════════════════════════════════════════════════
# 4. Plan & Schema Upgrades (brain/plan.py, brain/llm.py)
# ══════════════════════════════════════════════════════════════════════════════


def test_anthropic_and_openai_schemas_stay_under_24_optional_params_and_include_walk_and_session() -> None:
    llm = BrainLLM(_FakeKeys(), _FakeTransport({}))  # type: ignore[arg-type]
    anth_schema = llm.payload(HAIKU, "hello")["output_config"]["format"]["schema"]
    oai_schema = llm.openai_ws_event(TERRA_PRIORITY, "hello")["text"]["format"]["schema"]

    assert anth_schema is PLAN_SCHEMA
    assert oai_schema is PLAN_SCHEMA
    anth_opt = _count_optional_params(anth_schema)
    oai_opt = _count_optional_params(oai_schema)
    assert anth_opt == 19 <= 24
    assert oai_opt == 19 <= 24
    assert anth_schema["properties"]["walk"]["enum"] == ["teach", "exit", "other"]
    assert STEP_SCHEMA["properties"]["fast"]["enum"] == list(FAST)
    assert "session" in FAST

    # SYSTEM stays lean, includes new docs, and does NOT add speed-phrase expansion
    assert len(SYSTEM) < 11_500
    for needle in ("quote", "mode", "insert", '"walk"', "setDnd", "isDnd", "session"):
        assert needle in SYSTEM
    assert "go even faster" not in SYSTEM.lower()


def test_plan_parses_inline_word_quote_and_nth_from_args() -> None:
    p = parse_plan({
        "done": True,
        "steps": [
            {"op": "double_click", "target": "paragraph", "args": json.dumps({"quote": "quarterly", "nth": 2})},
            {"op": "click", "target": "editor", "args": json.dumps({"quote": "TODO"})},
            {"op": "drag", "target": "doc", "to": "doc", "args": json.dumps({"quote": "hello", "nth": 3})},
        ],
    })
    assert p.steps[0].quote == "quarterly" and p.steps[0].nth == 2
    assert "quote='quarterly'#2" in p.steps[0].describe()
    assert p.steps[1].quote == "TODO" and p.steps[1].nth == 1
    assert "quote='TODO'" in p.steps[1].describe() and "#1" not in p.steps[1].describe()
    assert p.steps[2].quote == "hello" and p.steps[2].nth == 3

    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "click", "target": "x", "args": '{"quote":"a","nth":0}'}]})
    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "click", "target": "x", "args": '{"quote":"a","nth":true}'}]})
    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "click", "target": "x", "args": '{"quote":123}'}]})
    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "type", "text": "hi", "args": '{"quote":"a"}'}]})


def test_plan_parses_insert_mode_and_resolves_typing_modes_without_breaking_replace_append() -> None:
    p = parse_plan({
        "done": True,
        "steps": [
            {"op": "type", "text": ":\nAutumn leaves fall slow", "args": json.dumps({"mode": "insert"})},
            {"op": "type", "text": " more", "args": json.dumps({"mode": "append"})},
            {"op": "type", "text": "fresh", "args": json.dumps({"mode": "replace"})},
        ],
    })
    assert p.steps[0].mode == "insert" and not p.steps[0].append
    assert "(insert)" in p.steps[0].describe()
    assert p.steps[1].mode == "append" and p.steps[1].append is True
    assert p.steps[2].mode == "replace" and not p.steps[2].append

    # Explicit mode always wins
    assert resolve_type_mode(p.steps[0], "put a colon and write a haiku") == "insert"
    assert wants_append(p.steps[0], "append something") is False
    assert resolve_type_mode(p.steps[1], "set title to more") == "append"
    assert resolve_type_mode(p.steps[2], "append fresh") == "replace"
    assert wants_append(p.steps[2], "append fresh") is False

    # Utterance inference: insert-at-caret vs append vs replace
    assert resolve_type_mode(Step("type", text=":"), "insert a colon here") == "insert"
    assert resolve_type_mode(Step("type", text="hello"), "type hello at the cursor") == "insert"
    assert resolve_type_mode(Step("type", text="draft "), "insert draft before the title") == "insert"
    assert resolve_type_mode(Step("type", text="Q3 roadmap"),
                             "Set the title to Q3 roadmap and add 'call mom' to the end of the notes",
                             target="entry 'Title'") == "replace"
    assert resolve_type_mode(Step("type", text="call mom"),
                             "Set the title to Q3 roadmap and add 'call mom' to the end of the notes",
                             target="entry 'Notes'") == "append"
    # "insert" inside the typed payload itself never falsely triggers insert mode
    assert resolve_type_mode(Step("type", text="insert mode"), "set the title to insert mode",
                             target="entry 'Title'") == "replace"

    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "type", "text": "x", "args": '{"mode":"overwrite"}'}]})
    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "click", "target": "x", "args": '{"mode":"insert"}'}]})

    # fast: screenshot legitimately uses args={"mode": "region"|"fullscreen"|"windows"|"smart"} and must stay untouched
    for shot_mode in ("region", "fullscreen", "windows", "smart"):
        ps = parse_plan({
            "done": True,
            "steps": [{"op": "fast", "fast": "screenshot", "args": json.dumps({"mode": shot_mode})}],
        })
        assert ps.steps[0].fast == "screenshot"
        assert ps.steps[0].args == {"mode": shot_mode}
        assert ps.steps[0].mode == ""
    with pytest.raises(PlanError):
        parse_plan({"done": True, "steps": [{"op": "fast", "fast": "screenshot", "mode": "insert",
                                             "args": '{"mode":"region"}'}]})


def test_plan_walk_field_and_streaming_parser_and_session_fast_action() -> None:
    p_teach = parse_plan({"walk": "teach", "say": "Click Appearance.", "steps": [], "done": True})
    assert p_teach.walk == "teach"
    p_exit = parse_plan({"walk": "exit", "steps": [{"op": "click", "target": "Dark"}], "done": True})
    assert p_exit.walk == "exit"
    p_other = parse_plan({"walk": "other", "steps": [{"op": "fast", "fast": "mute", "args": '{"mute":true}'}], "done": True})
    assert p_other.walk == "other"
    p_ign = parse_plan({"ignore": True, "walk": "exit", "steps": [], "done": True})
    assert p_ign.ignore is True and p_ign.walk == ""

    with pytest.raises(PlanError):
        parse_plan({"walk": "bogus", "steps": [], "done": True})

    # IncrementalPlanParser handles walk cleanly alongside say and first_step
    says: list[str] = []
    firsts: list[dict[str, Any]] = []
    inc = IncrementalPlanParser(on_say=says.append, on_first_step=firsts.append)
    raw = json.dumps({"walk": "teach", "say": "Step 2 next.", "steps": [{"op": "check", "target": "1"}], "done": True})
    for i in range(0, len(raw), 7):
        inc.feed(raw[i:i + 7])
    assert inc.walk == "teach"
    assert inc.say_text == "Step 2 next."
    assert firsts == [{"op": "check", "target": "1"}]

    # Chained "Close this window and go to sleep" through planner
    p_chain = parse_plan({
        "done": True,
        "steps": [
            {"op": "fast", "fast": "window_action", "args": json.dumps({"action": "close"})},
            {"op": "fast", "fast": "session", "args": json.dumps({"action": "sleep"})},
        ],
    })
    assert p_chain.steps[1].fast == "session" and p_chain.steps[1].args == {"action": "sleep"}
    assert needs_confirm(p_chain.steps[1]) is None

    # All allowed session actions parse; speed actions are strictly rejected
    for act in SESSION_ACTIONS:
        ps = parse_plan({"done": True, "steps": [{"op": "fast", "fast": "session", "args": json.dumps({"action": act})}]})
        assert ps.steps[0].args["action"] == act
    for banned in ("faster", "speed_up", "go_faster", "slower", ""):
        with pytest.raises(PlanError):
            parse_plan({"done": True, "steps": [{"op": "fast", "fast": "session", "args": json.dumps({"action": banned})}]})


def test_confirm_reply_continue_and_decline_with_correction() -> None:
    # "continue" counts as decisive approval
    for yes_txt in ("continue", "Continue.", "Yes, continue", "Please continue", "Go ahead and continue"):
        assert confirm_reply(yes_txt) is True, yes_txt
        assert parse_confirm_reply(yes_txt) == ConfirmReply("approve")
        assert confirm_correction(yes_txt) is None

    # Decline-with-correction preserves trailing correction and returns None from confirm_reply (so brain runs it!)
    cases = [
        ("No, send it to Bob instead", "send it to Bob instead"),
        ("Wait, send it to Bob instead", "send it to Bob instead"),
        ("No, do X instead", "do X instead"),
        ("No, click the second one", "click the second one"),
        ("No, use Firefox", "use Firefox"),
        ("No, open Slack instead", "open Slack instead"),
        ("Nope, click Save instead", "click Save instead"),
        ("No, don't send it, save it as a draft instead", "save it as a draft instead"),
        ("No, don't send it to Alice, send it to Bob instead", "send it to Bob instead"),
        ("Wait, change the subject first", "change the subject first"),
        ("No, open Slack", "open Slack"),
        ("No, the second one instead", "the second one instead"),
        ("Yes, but change the name first.", "change the name first."),
        ("Sure, switch to Chrome instead", "switch to Chrome instead"),
    ]
    for txt, want_corr in cases:
        parsed = parse_confirm_reply(txt, "Send message in Discord")
        assert parsed.kind == "correct", f"{txt!r} -> {parsed}"
        assert parsed.correction == want_corr
        assert confirm_correction(txt, "Send message in Discord") == want_corr
        assert confirm_reply(txt, "Send message in Discord") is None
        assert not weak_yes(txt)

    # Pure, polite, and explanatory declines remain False with no correction
    for no_txt in (
        "no", "nope", "No wait", "No, don't send it", "No, wait a second",
        "No, I changed my mind", "Never mind.", "Hold on... hold on.",
        "Yeah, don't send it", "yes actually cancel", "I'm not sure", "no thanks",
        "No, don't delete the account",
        "No, don't send it to Bob",
        "No, not now, maybe later",
        "No thanks, I'll do it myself",
        "No, that's wrong",
        "no it's fine",
        "No, I'm good",
        "No, don't send it to Bob, it's wrong",
        "No, do it later",
    ):
        parsed = parse_confirm_reply(no_txt, "Delete account")
        assert parsed.kind == "decline", f"{no_txt!r} -> {parsed}"
        assert confirm_reply(no_txt, "Delete account") is False
        assert confirm_correction(no_txt, "Delete account") is None
