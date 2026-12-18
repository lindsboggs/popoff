"""``gemini-decision-2`` is the default decision model everywhere (daemon, CLI, turn-taking, benches); v1 stays
registered only for explicit A/B benches and the live daemon has no path back to it. No network."""
from typing import Any

import pytest

from popoff.cli import daemon_config, parser
from popoff.core.types import Candidate, GRect
from popoff.daemon import DaemonConfig
from popoff.models import registry
from popoff.models.creds import Secret
from popoff.models.deciders import Decider
from popoff.voice.turn_decider import TurnDecider


class _Keys:
    def get(self, provider: str) -> Secret | None:
        return Secret("AIzaTestKey123456789012345", provider) if provider == "google" else None


class _Transport:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]):
        self.calls.append((url, headers, payload))
        return self.reply, 40.0, 140.0


def test_registry_pins_decision_2_wire_and_price_and_keeps_v1_for_ab() -> None:
    assert registry.DEFAULT_DECIDER == "gemini-decision-2"
    v2 = registry.get("gemini-decision-2")
    assert (v2.kind, v2.provider, v2.model, v2.style) == ("decider", "google", "gemini-decision-2", "gemini_decisions")
    assert v2.endpoint == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert (v2.price.input, v2.price.output) == (0.10, 0.0)
    assert registry.get("gemini-decision-1").model == "gemini-decision-1"  # bench/decision2.py A/B still resolves


def test_runtime_and_cli_defaults_select_decision_2() -> None:
    assert DaemonConfig().decider == "gemini-decision-2"
    a = parser().parse_args(["daemon"])
    assert a.decider == "gemini-decision-2" and daemon_config(a).decider == "gemini-decision-2"
    assert parser().parse_args(["daemon", "--decider", "openai-luna-decisions"]).decider == "openai-luna-decisions"
    assert parser().parse_args(["bench", "laneb"]).decider == "gemini-decision-2"
    assert parser().parse_args(["bench", "laneb", "--decider", "gemini-decision-1"]).decider == "gemini-decision-1"
    td = TurnDecider()
    assert td.model_id == "gemini-decision-2" and td.spec is registry.get("gemini-decision-2")


def test_daemon_cli_rejects_decision_1_and_unknown_deciders() -> None:
    for bad in ("gemini-decision-1", "nope"):
        with pytest.raises(SystemExit):
            parser().parse_args(["daemon", "--decider", bad])
    with pytest.raises(SystemExit):
        parser().parse_args(["bench", "laneb", "--decider", "nope"])


def test_tier1_decider_sends_decision_2_and_bills_input_only() -> None:
    t = _Transport({"answers": {"pick": {"probabilities": {"7": 0.9, "NONE": 0.1}}},
                    "usage": {"total_input_tokens": 2000, "total_output_tokens": 3}})
    d = Decider(registry.get(registry.DEFAULT_DECIDER), _Keys(), t)  # type: ignore[arg-type]
    ch = d.choose("click save", [Candidate(7, "push button", "Save", GRect(0, 0, 10, 10))])
    url, headers, payload = t.calls[0]
    assert url.endswith("/v1beta/decisions") and "x-goog-api-key" in headers
    assert payload["model"] == "gemini-decision-2"
    assert ch.id == 7 and ch.usage.model == "gemini-decision-2"
    assert ch.usage.in_tok == 2000 and ch.usage.out_tok == 0
    assert ch.usage.usd == pytest.approx(2000 * 0.10 / 1e6)


def test_turn_decider_default_sends_decision_2_and_bills_input_only() -> None:
    t = _Transport({"answers": {"turn": {"probabilities": {"ACT_NOW": 0.95, "WAIT": 0.05}}},
                    "usage": {"total_input_tokens": 120}})
    action, conf, usage = TurnDecider(_Keys(), t)._call_model("click save changes")  # type: ignore[arg-type]
    assert t.calls[0][2]["model"] == "gemini-decision-2"
    assert (action, usage.model, usage.in_tok) == ("ACT_NOW", "gemini-decision-2", 120)
    assert usage.usd == pytest.approx(120 * 0.10 / 1e6)
