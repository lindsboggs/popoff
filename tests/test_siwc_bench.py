"""Offline tests for the SIWC bench tool. Network boundaries are faked (an httpx MockTransport standing in for
auth.openai.com; a replaying SSE transport for the inference APIs); the loopback callback server is real."""
from __future__ import annotations

import base64
import hashlib
import json
import secrets
import stat
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from popoff.bench import siwc_terra as st

# ── a real RSA key + RS256 signer (stdlib only) so ID-token verification runs for real ──

def _probable_prime(bits: int) -> int:
    while True:
        n = secrets.randbits(bits) | (1 << (bits - 1)) | 1
        if all(n % p for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)) and _miller_rabin(n):
            return n


def _miller_rabin(n: int, rounds: int = 24) -> bool:
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for _ in range(rounds):
        x = pow(secrets.randbelow(n - 3) + 2, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


class RSAKey:
    def __init__(self, kid: str = "k1") -> None:
        e = 65537
        while True:
            p, q = _probable_prime(512), _probable_prime(512)
            phi = (p - 1) * (q - 1)
            if p != q and phi % e and (p * q).bit_length() == 1024:
                break
        self.n, self.e, self.d, self.kid = p * q, e, pow(e, -1, phi), kid

    def jwk(self) -> dict[str, Any]:
        def u(i: int) -> str:
            return st.b64url(i.to_bytes((i.bit_length() + 7) // 8, "big"))
        return {"kty": "RSA", "kid": self.kid, "alg": "RS256", "use": "sig", "n": u(self.n), "e": u(self.e)}

    def sign(self, claims: dict[str, Any], kid: str | None = None) -> str:
        h = st.b64url(json.dumps({"alg": "RS256", "kid": kid or self.kid, "typ": "JWT"}).encode())
        p = st.b64url(json.dumps(claims).encode())
        k = (self.n.bit_length() + 7) // 8
        t = st._SHA256_DIGEST_INFO + hashlib.sha256(f"{h}.{p}".encode()).digest()
        em = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
        sig = pow(int.from_bytes(em, "big"), self.d, self.n).to_bytes(k, "big")
        return f"{h}.{p}.{st.b64url(sig)}"


@pytest.fixture(scope="module")
def key() -> RSAKey:
    return RSAKey()


# ── fake auth.openai.com ──

ISSUED = "oaiapp_TESTclient123"


class FakeOpenAIAuth:
    def __init__(self, key: RSAKey) -> None:
        self.key = key
        self.pending: dict[str, dict[str, str]] = {}  # code -> authorize params
        self.token_forms: list[dict[str, str]] = []
        self.revoked: list[dict[str, str]] = []
        self.n_tokens = 0
        self.sub = "user-abc"

    def tokens(self, client_id: str, nonce: str | None) -> dict[str, Any]:
        self.n_tokens += 1
        now = int(time.time())
        claims = {"iss": st.ISSUER, "aud": client_id, "sub": self.sub, "email": "user@example.test",
                  "iat": now, "exp": now + 3600}
        if nonce:
            claims["nonce"] = nonce
        return {"access_token": f"at-{self.n_tokens}-{secrets.token_hex(8)}",
                "refresh_token": f"rt-{self.n_tokens}-{secrets.token_hex(8)}", "id_token": self.key.sign(claims),
                "token_type": "Bearer", "expires_in": 3600, "earliest_refresh_at": now + 60,
                "scope": "chatgpt.tokens.use.direct email offline_access openid profile resource.invoke"}

    def handler(self, req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == st.DISCOVERY_URL:
            return httpx.Response(200, json={
                "issuer": st.ISSUER, "authorization_endpoint": f"{st.ISSUER}/api/accounts/authorize",
                "token_endpoint": f"{st.ISSUER}/api/accounts/oauth/token",
                "revocation_endpoint": f"{st.ISSUER}/api/accounts/oauth/revoke",
                "jwks_uri": f"{st.ISSUER}/.well-known/jwks.json"})
        if url.endswith("/jwks.json"):
            return httpx.Response(200, json={"keys": [self.key.jwk()]})
        form = {k: v[0] for k, v in parse_qs(req.content.decode()).items()}
        if url.endswith("/oauth/token"):
            self.token_forms.append(form)
            if form.get("resource") != st.RESOURCE or form.get("client_id") in (None, st.DYNAMIC_CLIENT):
                return httpx.Response(400, json={"error": "invalid_request"})
            if form["grant_type"] == "authorization_code":
                auth = self.pending.pop(form["code"], None)
                challenge = st.b64url(hashlib.sha256(form["code_verifier"].encode()).digest())
                if (auth is None or auth["code_challenge"] != challenge or auth["redirect_uri"] != form["redirect_uri"]
                        or "scope" in form):
                    return httpx.Response(400, json={"error": "invalid_grant"})
                return httpx.Response(200, json=self.tokens(form["client_id"], auth["nonce"]))
            if form["grant_type"] == "refresh_token":
                if "scope" in form:
                    return httpx.Response(400, json={"error": "invalid_scope"})
                return httpx.Response(200, json=self.tokens(form["client_id"], None))
        if url.endswith("/oauth/revoke"):
            self.revoked.append(form)
            return httpx.Response(200)
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def browser(self, returned_client: str | None = ISSUED) -> Any:
        """Plays the user's browser: approve, then hit the loopback callback like OpenAI's redirect would."""
        seen: dict[str, Any] = {}

        def go(url: str) -> None:
            q = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
            seen.update(q)
            code = "code-" + secrets.token_hex(6)
            self.pending[code] = q
            params = {"code": code, "state": q["state"], "scope": q["scope"]}
            if returned_client:
                params["client_id"] = returned_client
            r = httpx.get(q["redirect_uri"], params=params)
            seen["callback_status"] = r.status_code
        go.seen = seen  # type: ignore[attr-defined]
        return go


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


# ── PKCE / authorize URL ──

def test_pkce_s256_and_new_registration_url() -> None:
    verifier, challenge = st.pkce_pair()
    assert 43 <= len(verifier) <= 128 and set(verifier) <= set(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
    assert challenge == base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    url = st.authorize_url("https://auth.openai.com/api/accounts/authorize", client_id=st.DYNAMIC_CLIENT,
                           redirect_uri="http://127.0.0.1:5555/auth/callback", state="S", nonce="N",
                           challenge=challenge, host_id="urn:uuid:1234")
    u = urlsplit(url)
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    assert f"{u.scheme}://{u.netloc}{u.path}" == "https://auth.openai.com/api/accounts/authorize"
    assert q == {"client_id": "dynamic_agent_client", "agent_name_hint": "PopOff", "ext_agent_host_id": "urn:uuid:1234",
                 "response_type": "code", "redirect_uri": "http://127.0.0.1:5555/auth/callback",
                 "scope": "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct",
                 "resource": "https://api.openai.com/v1", "state": "S", "nonce": "N",
                 "code_challenge_method": "S256", "code_challenge": challenge}


def test_reauthorize_url_uses_issued_client_and_omits_agent_name() -> None:
    q = parse_qs(urlsplit(st.authorize_url("https://x/authorize", client_id=ISSUED, redirect_uri="r", state="s",
                                           nonce="n", challenge="c", host_id="h", login_hint="a@b.c")).query)
    assert q["client_id"] == [ISSUED] and "agent_name_hint" not in q and q["login_hint"] == ["a@b.c"]
    assert q["ext_agent_host_id"] == ["h"] and "id_token_hint" not in q


# ── loopback callback ──

def test_callback_ignores_wrong_state_and_foreign_paths_then_accepts() -> None:
    srv = st.CallbackServer("good-state")
    uri = srv.start()
    try:
        assert uri.startswith("http://127.0.0.1:") and uri.endswith("/auth/callback") and srv.port > 0
        assert httpx.get(uri, params={"code": "c", "state": "bad", "client_id": ISSUED}).status_code == 400
        assert httpx.get(uri.replace("/auth/callback", "/callback"),
                         params={"code": "c", "state": "good-state"}).status_code == 404
        assert not srv._done.is_set()  # neither consumed the pending attempt
        assert httpx.get(uri, params={"code": "c1", "state": "good-state", "client_id": ISSUED}).status_code == 200
        assert srv.wait(2) == st.CallbackResult("c1", ISSUED)
    finally:
        srv.close()


@pytest.mark.parametrize("saved,params,code", [
    (None, {"code": "c"}, "registration_incomplete"),  # new registration must return an issued client id
    (None, {"code": "c", "client_id": "dynamic_agent_client"}, "registration_incomplete"),
    (ISSUED, {"code": "c", "client_id": "oaiapp_OTHER"}, "registration_incomplete"),  # never swap registrations
    (None, {"code": "c", "client_id": ISSUED, "iss": "https://evil.example"}, "registration_incomplete"),
    (None, {"error": "access_denied"}, "access_denied"),
])
def test_callback_rejections(saved: str | None, params: dict[str, str], code: str) -> None:
    srv = st.CallbackServer("s", saved)
    uri = srv.start()
    try:
        httpx.get(uri, params={**params, "state": "s"})
        with pytest.raises(st.SiwcError) as ei:
            srv.wait(2)
        assert ei.value.code == code
    finally:
        srv.close()


def test_reauth_callback_without_client_id_keeps_saved_one() -> None:
    srv = st.CallbackServer("s", ISSUED)
    uri = srv.start()
    try:
        httpx.get(uri, params={"code": "c", "state": "s"})
        assert srv.wait(2).client_id == ISSUED
    finally:
        srv.close()


# ── ID token ──

def test_id_token_verification(key: RSAKey) -> None:
    now = time.time()
    good = {"iss": st.ISSUER, "aud": ISSUED, "sub": "u", "iat": int(now), "exp": int(now) + 600, "nonce": "N"}
    jwks = {"keys": [key.jwk()]}
    assert st.verify_id_token(key.sign(good), jwks, client_id=ISSUED, nonce="N")["sub"] == "u"
    bad_cases = [
        ({**good, "aud": "oaiapp_other"}, "N"), ({**good, "nonce": "X"}, "N"),
        ({**good, "exp": int(now) - 600}, "N"), ({**good, "iss": "https://evil"}, "N"),
    ]
    for claims, nonce in bad_cases:
        with pytest.raises(st.SiwcError):
            st.verify_id_token(key.sign(claims), jwks, client_id=ISSUED, nonce=nonce)
    h, p, s = key.sign(good).split(".")
    tampered = st.b64url(json.dumps({**good, "sub": "attacker"}).encode())
    with pytest.raises(st.SiwcError, match="bad signature"):
        st.verify_id_token(f"{h}.{tampered}.{s}", jwks, client_id=ISSUED, nonce="N")
    with pytest.raises(st.SiwcError, match="not in JWKS"):
        st.verify_id_token(key.sign(good, kid="other"), jwks, client_id=ISSUED, nonce="N")


# ── login / refresh / logout against the fake auth server ──

def test_login_end_to_end_saves_private_record_and_reauth_reuses_client(tmp_path: Path, key: RSAKey) -> None:
    fake = FakeOpenAIAuth(key)
    store = st.AuthStore(tmp_path / "cfg" / "siwc-auth.json")
    browser = fake.browser()
    printed: list[str] = []
    rec = st.login(store, http=fake.client(), browser=browser, timeout=5, emit=printed.append)
    seen = browser.seen
    assert seen["callback_status"] == 200
    assert seen["client_id"] == "dynamic_agent_client" and seen["agent_name_hint"] == "PopOff"
    assert seen["ext_agent_host_id"].startswith("urn:uuid:") and seen["code_challenge_method"] == "S256"
    assert any(seen["state"] in line for line in printed)  # the clickable authorize URL was printed
    saved = json.loads(store.path.read_text())
    assert saved == rec and _mode(store.path) == 0o600 and _mode(store.host_path) == 0o600
    assert _mode(store.path.parent) == 0o700
    assert saved["client_id"] == ISSUED and saved["subject"] == "user-abc" and saved["plan_usage"] is True
    assert saved["ext_agent_host_id"] == seen["ext_agent_host_id"] == store.host_id()
    assert saved["access_token"].startswith("at-1") and saved["refresh_token"].startswith("rt-1")
    assert saved["id_token"] and saved["expires_at"] > time.time() + 3000
    assert fake.token_forms[0]["client_id"] == ISSUED  # exchange uses the issued id, not dynamic_agent_client

    browser2 = fake.browser(returned_client=None)  # re-authorization may omit client_id
    rec2 = st.login(store, http=fake.client(), browser=browser2, timeout=5, emit=lambda _s: None)
    assert browser2.seen["client_id"] == ISSUED and "agent_name_hint" not in browser2.seen
    assert browser2.seen["ext_agent_host_id"] == saved["ext_agent_host_id"]
    assert browser2.seen["login_hint"] == "user@example.test"
    assert rec2["client_id"] == ISSUED and rec2["access_token"].startswith("at-2")


def test_login_rejects_a_different_account_on_reauth(tmp_path: Path, key: RSAKey) -> None:
    fake = FakeOpenAIAuth(key)
    store = st.AuthStore(tmp_path / "siwc-auth.json")
    st.login(store, http=fake.client(), browser=fake.browser(), timeout=5, emit=lambda _s: None)
    before = store.path.read_text()
    fake.sub = "someone-else"
    with pytest.raises(st.SiwcError) as ei:
        st.login(store, http=fake.client(), browser=fake.browser(), timeout=5, emit=lambda _s: None)
    assert ei.value.code == "account_mismatch" and store.path.read_text() == before


def test_refresh_rotates_tokens_together_with_issued_client(tmp_path: Path, key: RSAKey) -> None:
    fake = FakeOpenAIAuth(key)
    store = st.AuthStore(tmp_path / "siwc-auth.json")
    first = st.login(store, http=fake.client(), browser=fake.browser(), timeout=5, emit=lambda _s: None)
    assert st.refresh(store, http=fake.client()) == first  # still valid: no network refresh
    assert len(fake.token_forms) == 1
    new = st.refresh(store, http=fake.client(), force=True)
    form = fake.token_forms[-1]
    assert form == {"grant_type": "refresh_token", "client_id": ISSUED, "refresh_token": first["refresh_token"],
                    "resource": st.RESOURCE}
    assert new["access_token"] != first["access_token"] and new["refresh_token"] != first["refresh_token"]
    assert json.loads(store.path.read_text()) == new and _mode(store.path) == 0o600
    assert new["client_id"] == ISSUED and new["ext_agent_host_id"] == first["ext_agent_host_id"]


def test_logout_revokes_refresh_token_and_keeps_registration(tmp_path: Path, key: RSAKey) -> None:
    fake = FakeOpenAIAuth(key)
    store = st.AuthStore(tmp_path / "siwc-auth.json")
    rec = st.login(store, http=fake.client(), browser=fake.browser(), timeout=5, emit=lambda _s: None)
    assert st.logout(store, http=fake.client()) is True
    assert fake.revoked == [{"token": rec["refresh_token"], "token_type_hint": "refresh_token", "client_id": ISSUED}]
    after = json.loads(store.path.read_text())
    assert not {"access_token", "refresh_token", "id_token"} & after.keys()
    assert after["client_id"] == ISSUED and after["ext_agent_host_id"] == rec["ext_agent_host_id"]
    assert after["status"] == "signed_out" and _mode(store.path) == 0o600


# ── service tier guard / request bodies ──

@pytest.mark.parametrize("tier", ["ultra", "ultra_fast", "max", "flex", "scale", "auto", "Priority", ""])
def test_only_default_and_priority_tiers_can_be_sent(tier: str) -> None:
    with pytest.raises(st.ForbiddenTier):
        st.check_tier(tier)
    with pytest.raises(st.ForbiddenTier):
        st.Arm("x", "siwc", tier)
    with pytest.raises(st.ForbiddenTier):
        st.guard_payload({"model": st.MODEL, "service_tier": tier})


def test_openai_body_applies_siwc_rules_to_both_routes() -> None:
    base = {"model": "other", "instructions": "sys", "input": [{"role": "user", "content": "hi"}],
            "max_output_tokens": 600, "temperature": 0, "metadata": {"a": 1}, "service_tier": "ultra", "store": True}
    siwc = st.openai_body(base, st.Arm("siwc-priority", "siwc", "priority"), "low")
    plat = st.openai_body(base, st.Arm("platform-priority", "platform", "priority"), "low")
    assert siwc == plat == {"model": st.MODEL, "instructions": "sys", "input": [{"role": "user", "content": "hi"}],
                            "reasoning": {"effort": "low"}, "store": False, "stream": True,
                            "service_tier": "priority"}
    omitted = st.openai_body(base, st.Arm("siwc-omit", "siwc", None), "none")
    assert "service_tier" not in omitted
    with pytest.raises(ValueError):
        st.openai_body({"input": [{"role": "system", "content": "x"}]}, st.Arm("a", "siwc", None), "low")


# ── SSE parsing and one streamed call through a replaying transport ──

OPENAI_EVENTS = [
    ("response.created", {"type": "response.created", "response": {"status": "in_progress",
                                                                   "service_tier": "priority"}}),
    ("response.output_text.delta", {"type": "response.output_text.delta", "delta": '{"found": true, '}),
    ("response.output_text.delta", {"type": "response.output_text.delta", "delta": '"box": [1,2,30,40]}'}),
    ("response.completed", {"type": "response.completed", "response": {
        "status": "completed", "service_tier": "default",
        "usage": {"input_tokens": 1500, "input_tokens_details": {"cached_tokens": 1024}, "output_tokens": 90,
                  "output_tokens_details": {"reasoning_tokens": 64}}}}),
]


def test_openai_stream_parses_text_tier_and_reasoning() -> None:
    acc = st.OpenAIStream()
    for name, ev in OPENAI_EVENTS:
        acc.on_event(name, ev)
    assert acc.text == '{"found": true, "box": [1,2,30,40]}' and acc.completed and not acc.error_code
    assert acc.service_tier == "default"  # the terminal event's echo wins
    assert acc.usage == {"in_tok": 1500, "cached_tok": 1024, "out_tok": 90, "reasoning_tok": 64}
    assert acc.first_token_ms is not None and acc.first_event_ms is not None

    failed = st.OpenAIStream()
    failed.on_event("response.failed", {"type": "response.failed", "response": {
        "error": {"code": "subscription_sharing_usage_limit_exceeded", "message": "limit"}}})
    assert failed.error_code == "subscription_sharing_usage_limit_exceeded" and not failed.completed


def test_anthropic_stream_parses_text_and_usage() -> None:
    acc = st.AnthropicStream()
    for ev in [{"type": "message_start", "message": {"usage": {"input_tokens": 10, "cache_read_input_tokens": 4000,
                                                               "service_tier": "standard"}}},
               {"type": "content_block_delta", "delta": {"type": "text_delta", "text": '{"steps":[],'}},
               {"type": "content_block_delta", "delta": {"type": "text_delta", "text": '"done":true}'}},
               {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 12}},
               {"type": "message_stop"}]:
        acc.on_event("", ev)
    assert acc.text == '{"steps":[],"done":true}' and acc.completed and acc.stop_reason == "end_turn"
    assert acc.raw_usage["output_tokens"] == 12 and acc.raw_usage["cache_read_input_tokens"] == 4000


@pytest.mark.parametrize("text,expect", [
    ('HTTP 400 from api.openai.com: {"error": {"code": "subscription_sharing_unsupported_capability", '
     '"param": "service_tier", "message": "nope"}}', ("subscription_sharing_unsupported_capability", "service_tier",
                                                       "nope")),
    ('HTTP 503 from api.openai.com: {"detail": "Direct routing unavailable"}', ("", "", "Direct routing unavailable")),
    ('HTTP 400 from api.openai.com: {"error": {"code": "invalid_value", "param": "reasoning.effort", "mess',
     ("invalid_value", "reasoning.effort", "")),
])
def test_parse_error_body(text: str, expect: tuple[str, str, str]) -> None:
    assert st.parse_error_body(text) == expect


class ReplayTransport:
    """Stands in for the HTTP/2 transport: replays canned SSE events, records what would have been sent."""

    def __init__(self, events: list[tuple[str, dict[str, Any]]]) -> None:
        self.events = events
        self.sent: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def warm_if_stale(self, *_a: Any) -> None:
        return None

    def post_sse(self, url: str, headers: dict[str, str], payload: dict[str, Any], on_event: Any = None,
                 timeout: Any = None) -> tuple[list[Any], float, float]:
        self.sent.append((url, headers, payload))
        for name, ev in self.events:
            on_event(name, ev)
        return self.events, 5.0, 9.0


class FakeSession:
    def token(self) -> str:
        return "siwc-access-token-xyz"


def test_siwc_call_bills_zero_api_spend_and_reports_list_price() -> None:
    t = ReplayTransport(OPENAI_EVENTS)
    caller = st.Caller(t, "low", st.Prices(priority_mult=2.0), FakeSession())  # type: ignore[arg-type]
    arm = st.Arm("siwc-priority", "siwc", "priority")
    res = caller.call(arm, caller.tiny_body(arm))
    url, headers, payload = t.sent[0]
    assert url == "https://api.openai.com/v1/responses" and headers["authorization"] == "Bearer siwc-access-token-xyz"
    assert not {"chatgpt-account-id", "openai-organization", "openai-project"} & {h.lower() for h in headers}
    assert payload["service_tier"] == "priority" and payload["store"] is False and payload["stream"] is True
    assert res["ok"] and res["tier_echo"] == "default" and res["reasoning_tok"] == 64
    billed, lst = caller.cost(arm, res, 0.0)
    assert billed == 0.0 and lst > 0  # echoed "default" -> list price billed at the default rate
    plat_billed, _ = caller.cost(st.Arm("platform-priority", "platform", "priority"), {**res, "tier_echo": ""}, 0.0)
    assert plat_billed == pytest.approx(2 * lst)


def test_call_refuses_a_forbidden_tier_body_before_sending() -> None:
    t = ReplayTransport(OPENAI_EVENTS)
    caller = st.Caller(t, "low", st.Prices(), FakeSession())  # type: ignore[arg-type]
    with pytest.raises(st.ForbiddenTier):
        caller.call(st.Arm("platform-default", "platform", "default"), {"model": st.MODEL, "service_tier": "ultra"})
    assert t.sent == []


# ── scoring and the summary ──

def test_plan_outcome_categories() -> None:
    from popoff.brain.plan import parse_plan
    assert st.plan_outcome(parse_plan({"steps": [], "done": True, "ignore": True})) == "ignored"
    assert st.plan_outcome(parse_plan({"steps": [{"op": "fast", "fast": "focus_window",
                                                  "args": '{"app": "discord"}'}], "done": True})) == "fast:focus_window"
    assert st.plan_outcome(parse_plan({"steps": [{"op": "click", "target": "Sam"},
                                                 {"op": "key", "keys": ["enter"], "destructive": True,
                                                  "label": "Send"}], "done": True})) == "confirm"
    assert st.plan_outcome(parse_plan({"steps": [], "done": True, "say": "It says Hi."})) == "say"


def test_summarize_renders_latency_table_and_paired_diffs() -> None:
    rows = []
    for rnd in range(6):
        for arm, base in (("siwc-default", 700), ("platform-default", 650), ("haiku", 600)):
            rows.append({"run": "r1", "round": rnd, "kind": "ground", "arm": arm, "ok": True, "correct": rnd % 2 == 0,
                         "first_ms": base - 100 + rnd, "total_ms": base + rnd * 10, "tier_echo": "default",
                         "reasoning_tok": 32, "usd": 0.0 if arm.startswith("siwc") else 0.001, "list_usd": 0.001})
    rows.append({"run": "r1", "round": 6, "kind": "ground", "arm": "siwc-default", "ok": False, "correct": False,
                 "first_ms": None, "total_ms": None, "usd": 0.0, "list_usd": 0.0, "status": 400,
                 "error_code": "subscription_sharing_unsupported_capability", "error_param": "service_tier"})
    md = st.summarize(rows)
    assert "| ground | siwc-default | 6/7 | 3/6 |" in md
    assert "| ground | siwc-default vs haiku | total | 6 | +100 |" in md
    assert "| ground | siwc-default vs platform-default | total | 6 | +50 |" in md
    assert "subscription_sharing_unsupported_capability service_tier ×1" in md
