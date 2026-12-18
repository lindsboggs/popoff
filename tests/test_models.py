"""Wire parsing of every provider style, coordinate mapping, and secret hygiene (no network)."""
from pathlib import Path
import pytest

from popoff.core.types import Candidate, Frame, GRect
from popoff.models import registry
from popoff.models.creds import KeyStore, Secret, redact
from popoff.models.deciders import Decider, build_options
from popoff.models.grounders import Grounder, extract_json, parse_box
from popoff.models.http import ProviderError

PORTRAIT = Frame(b"", GRect(6574, 14, 1412, 2532), 714, 1280)  # a portrait-monitor window, non-uniform scale


def test_box_2d_1000_maps_through_separate_x_y_scales() -> None:
    # Gemini order is [ymin, xmin, ymax, xmax] in 0..1000
    r = parse_box("box_2d_1000", {"box_2d": [500, 250, 600, 500]}, PORTRAIT)
    assert r == GRect(6574 + 353, 14 + 1266, 353, 253)


def test_pixel_xyxy_maps_back_to_global() -> None:
    r = parse_box("pixel_xyxy", {"box": [90, 70, 157, 104]}, PORTRAIT)
    assert r is not None and abs(r.x - (6574 + 178)) <= 1 and abs(r.y - (14 + 138)) <= 1


def test_degenerate_box_is_not_found() -> None:
    assert parse_box("pixel_xyxy", {"box": [10, 10, 10, 40]}, PORTRAIT) is None


def test_extract_json_from_fenced_reply() -> None:
    assert extract_json('```json\n{"found": false}\n```') == {"found": False}
    with pytest.raises(ProviderError):
        extract_json("I cannot see it")


def test_gemini_decision_parse_picks_top_probability() -> None:
    d = Decider(registry.get("gemini-decision-1"), None, None)  # type: ignore[arg-type]
    ranking, inp, _, _ = d.parse({"answers": {"pick": {"probabilities": {"3": 0.1, "NONE": 0.85, "7": 0.05}}},
                                  "usage": {"total_input_tokens": 812}})
    assert ranking[0] == ("NONE", 0.85) and inp == 812


def test_openai_decision_refusal_is_an_error() -> None:
    d = Decider(registry.get("openai-luna-decisions"), None, None)  # type: ignore[arg-type]
    with pytest.raises(ProviderError):
        d.parse({"answers": [{"name": "pick", "type": "refusal"}]})


def test_anthropic_grounder_counts_cached_tokens_as_input() -> None:
    g = Grounder(registry.get("claude-haiku-5-5"), None, None)  # type: ignore[arg-type]
    text, inp, cached, out = g.parse({"content": [{"type": "text", "text": '{"found": false}'}],
                                      "usage": {"input_tokens": 100, "cache_read_input_tokens": 1200,
                                                "output_tokens": 9}})
    assert (text, inp, cached, out) == ('{"found": false}', 1300, 1200, 9)


def test_wire_quirks_are_pinned() -> None:
    sonnet = Grounder(registry.get("claude-sonnet-5-5"), None, None)  # type: ignore[arg-type]
    assert sonnet.build("x", Frame(b"\xff", GRect(0, 0, 10, 10), 10, 10))["thinking"] != {"type": "disabled"}
    luna = Grounder(registry.get("openai-gpt-6-luna"), None, None)  # type: ignore[arg-type]
    p = luna.build("x", Frame(b"\xff", GRect(0, 0, 10, 10), 10, 10))
    assert p["reasoning"] == {"effort": "none"} and p["store"] is False


def test_row_context_disambiguates_repeated_controls() -> None:
    c = [Candidate(0, "link", "Open", GRect(0, 0, 5, 5), context="invoice.pdf · Jordan"),
         Candidate(1, "link", "Open", GRect(0, 9, 5, 5), context="notes.md · Alex")]
    opts = build_options(c, None)
    assert "invoice.pdf" in opts["0"] and "notes.md" in opts["1"] and "NONE" in opts


def test_secrets_never_survive_redaction() -> None:
    s = Secret("sk-proj-THISISNOTAREALKEY1234567890", "test")
    assert "THISISNOTAREAL" not in repr(s)
    msg = redact(f"HTTP 401: bad key sk-proj-THISISNOTAREALKEY1234567890 x-goog-api-key: AIzaFAKEFAKEFAKEFAKEFAKE123")
    assert "THISISNOTAREAL" not in msg and "AIzaFAKE" not in msg


def test_extract_json_ignores_trailing_junk() -> None:
    assert extract_json('{"found":true,"box":[1,2,3,4]}બ્ધ 】【assistant to=final }')["box"] == [1, 2, 3, 4]


def test_decider_respects_per_model_choice_cap() -> None:
    d = Decider(registry.get("explabs-luna-decisions-free"), None, None)  # type: ignore[arg-type]
    cands = [Candidate(i, "button", f"b{i}", GRect(0, i, 5, 5)) for i in range(127)]
    p = d.build("press b3", cands, None, "", None)
    assert len(p["questions"][0]["choices"]) == 64


def test_keystore_reads_popoff_dotenv_and_stays_isolated_for_explicit_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-secret-value")
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai-secret-value")
    # Explicit home must ignore host env vars and host keyring
    empty = KeyStore(home=tmp_path)
    assert empty.get("google") is None
    assert empty.get("openai") is None
    assert empty.get("anthropic") is None

    dotenv = tmp_path / ".config" / "popoff" / ".env"
    dotenv.parent.mkdir(parents=True)
    dotenv.write_text(
        'GEMINI_API_KEY="file-gemini-12345"\n'
        "export ANTHROPIC_API_KEY=file-anthropic-12345\n"
        "OPENAI_API_KEY=file-openai-12345 # inline comment\n"
        "EXPLABS_API_KEY=file-explabs-12345\n",
        encoding="utf-8",
    )
    ks = KeyStore(home=tmp_path)
    assert ks.get("google") is not None and ks.get("google").reveal() == "file-gemini-12345"  # type: ignore[union-attr]
    assert ks.get("google").source == "file:~/.config/popoff/.env:GEMINI_API_KEY"  # type: ignore[union-attr]
    assert ks.get("anthropic").reveal() == "file-anthropic-12345"  # type: ignore[union-attr]
    assert ks.get("openai").reveal() == "file-openai-12345"  # type: ignore[union-attr]
    assert ks.get("explabs").reveal() == "file-explabs-12345"  # type: ignore[union-attr]


def test_keystore_default_home_prefers_standard_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "env-google-fallback-1234")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-anthropic-1234")
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai-1234")
    monkeypatch.setenv("EXPLABS_API_KEY", "env-explabs-1234")
    ks = KeyStore()
    assert ks.get("google").source == "env:GOOGLE_API_KEY"  # type: ignore[union-attr]
    assert ks.get("anthropic").source == "env:ANTHROPIC_API_KEY"  # type: ignore[union-attr]
    assert ks.get("openai").source == "env:OPENAI_API_KEY"  # type: ignore[union-attr]
    assert ks.get("explabs").source == "env:EXPLABS_API_KEY"  # type: ignore[union-attr]
