"""``gpt-6.1-terra`` over Sign in with ChatGPT (SIWC) plan usage vs the OpenAI Platform API vs ``claude-haiku-5-5``.

Standalone bench tool; nothing in PopOff's runtime imports it.

    PYTHONPATH=src python -m popoff.bench.siwc_terra login            # prints the authorize URL (no browser unless --open)
    PYTHONPATH=src python -m popoff.bench.siwc_terra status
    PYTHONPATH=src python -m popoff.bench.siwc_terra probe [--full]   # 1 tiny call per arm: model / tier acceptance
    PYTHONPATH=src python -m popoff.bench.siwc_terra run --reps 1 --cap 0.25
    PYTHONPATH=src python -m popoff.bench.siwc_terra summarize
    PYTHONPATH=src python -m popoff.bench.siwc_terra logout           # revokes the refresh token, keeps the client id

SIWC wire, per developers.openai.com/siwc/token-sharing-open-source (fetched 2026-12-16) and OpenAI's
sign-in-with-chatgpt-devkit ``packages/local/src/oauth.ts``:

* Discovery ``https://auth.openai.com/.well-known/openid-configuration`` (authorize ``/api/accounts/authorize``, token
  ``/api/accounts/oauth/token``, revoke ``/api/accounts/oauth/revoke``, JWKS, RS256 ID tokens, PKCE ``S256`` only).
* First sign-in: ``client_id=dynamic_agent_client`` + ``agent_name_hint=PopOff`` + ``ext_agent_host_id``; the callback
  returns the issued ``client_id`` (``oaiapp_...``), saved before the code exchange and reused for every later
  sign-in, token exchange, refresh and revocation (``agent_name_hint`` omitted on re-authorization).
* ``scope=openid profile email offline_access resource.invoke chatgpt.tokens.use.direct``,
  ``resource=https://api.openai.com/v1``, loopback ``http://127.0.0.1:<port>/auth/callback`` (only the port may vary).
* Inference: ``POST https://api.openai.com/v1/responses`` with ``Authorization: Bearer <access_token>`` (no account or
  org header), ``store: false`` and ``stream: true`` required, success only on ``response.completed``. Preview
  limits reject ``max_output_tokens``, ``temperature``, ``metadata``, ``prompt_cache_retention``, ``user`` and
  more; a service-tier override can be refused with ``subscription_sharing_unsupported_capability`` (HTTP 400).

Service tiers: only ``default`` and ``priority`` ever leave this process. Ultra-fast (and every other tier) is refused
before any request is built (ultra-fast is disallowed on cost). Both OpenAI routes send byte-identical bodies
(SIWC's restrictions applied to both) so the only difference between them is the credential.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import fcntl
import hashlib
import hmac
import html
import http.server
import json
import os
import random
import re
import secrets
import statistics
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

# ── SIWC constants (verified against the official docs, see module docstring) ──

ISSUER = "https://auth.openai.com"
DISCOVERY_URL = f"{ISSUER}/.well-known/openid-configuration"
RESOURCE = "https://api.openai.com/v1"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
DYNAMIC_CLIENT = "dynamic_agent_client"
AGENT_NAME = "PopOff"
CALLBACK_PATH = "/auth/callback"
RESPONSES_URL = f"{RESOURCE}/responses"
MODELS_URL = f"{RESOURCE}/models"
USAGE_URL = "https://chatgpt.com/settings/usage"

MODEL = "gpt-6.1-terra"
ALLOWED_TIERS = ("default", "priority")
EFFORTS = ("none", "minimal", "low")
# SIWC preview limitations: unsupported Responses fields (sent on neither OpenAI route, so both bodies match)
SIWC_UNSUPPORTED = ("background", "conversation", "max_output_tokens", "max_tool_calls", "metadata", "moderation",
                    "multi_agent", "prompt", "prompt_cache_retention", "safety_identifier", "temperature",
                    "top_logprobs", "top_p", "truncation", "user", "previous_response_id")

DEFAULT_AUTH = Path.home() / ".config/popoff/siwc-auth.json"
CORPUS = Path("work/bench/corpus")
OUT = Path("work/bench/siwc-terra")
USER_AGENT = "PopOff-siwc-bench/0.1"


class SiwcError(RuntimeError):
    def __init__(self, code: str, msg: str = "") -> None:
        super().__init__(f"{code}: {msg}" if msg else code)
        self.code = code


class ForbiddenTier(ValueError):
    pass


# ── service-tier guard ──

def check_tier(tier: str | None) -> str | None:
    """``None`` (field omitted: the route's own default), ``default`` or ``priority``; anything else raises."""
    if tier is None or tier in ALLOWED_TIERS:
        return tier
    raise ForbiddenTier(f"service_tier {tier!r} is forbidden: only {' / '.join(ALLOWED_TIERS)} may be sent "
                        "(ultra-fast is banned on cost)")


def guard_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Last check before a body leaves the process."""
    check_tier(payload.get("service_tier"))
    return payload


# ── PKCE / authorize URL ──

def b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def b64url_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def random_value() -> str:
    return b64url(secrets.token_bytes(32))


def pkce_pair() -> tuple[str, str]:
    """(verifier, S256 challenge): base64url SHA-256 of the verifier, no padding (RFC 7636)."""
    verifier = random_value()
    return verifier, b64url(hashlib.sha256(verifier.encode()).digest())


def authorize_url(endpoint: str, *, client_id: str, redirect_uri: str, state: str, nonce: str, challenge: str,
                  host_id: str, login_hint: str = "", reconsent: bool = False) -> str:
    params = {"client_id": client_id, "response_type": "code", "redirect_uri": redirect_uri, "scope": SCOPES,
              "resource": RESOURCE, "state": state, "nonce": nonce, "code_challenge_method": "S256",
              "code_challenge": challenge, "ext_agent_host_id": host_id}
    if client_id == DYNAMIC_CLIENT:
        params["agent_name_hint"] = AGENT_NAME  # initial dynamic registration only
    if login_hint:
        params["login_hint"] = login_hint
    if reconsent:
        params["prompt"] = "consent"  # re-enable plan usage after a decline (docs: OAuth prompt=consent)
    # id_token_hint is deliberately never sent: the URL is printed to a terminal (the devkit omits it too)
    return f"{endpoint}?{urlencode(params)}"


def new_host_id() -> str:
    return f"urn:uuid:{uuid.uuid4()}"


# ── discovery / ID token ──

def discover(http: httpx.Client) -> dict[str, Any]:
    r = http.get(DISCOVERY_URL, headers={"accept": "application/json"})
    data = r.json() if r.status_code == 200 else None
    if not isinstance(data, dict) or data.get("issuer") != ISSUER:
        raise SiwcError("discovery_failed", f"HTTP {r.status_code}")
    for key in ("authorization_endpoint", "token_endpoint", "jwks_uri", "revocation_endpoint"):
        v = data.get(key)
        if not isinstance(v, str) or f"{urlsplit(v).scheme}://{urlsplit(v).netloc}" != ISSUER:
            raise SiwcError("discovery_failed", f"{key} is not on {ISSUER}")
    return data


_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


def rs256_verify(signing_input: bytes, signature: bytes, jwk: dict[str, Any]) -> bool:
    """RSASSA-PKCS1-v1_5 / SHA-256 signature check (RFC 8017 section 8.2.2), stdlib only."""
    n = int.from_bytes(b64url_decode(jwk["n"]), "big")
    e = int.from_bytes(b64url_decode(jwk["e"]), "big")
    k = (n.bit_length() + 7) // 8
    if len(signature) != k or k < 128:
        return False
    s = int.from_bytes(signature, "big")
    if s >= n:
        return False
    em = pow(s, e, n).to_bytes(k, "big")
    t = _SHA256_DIGEST_INFO + hashlib.sha256(signing_input).digest()
    if k < len(t) + 11:
        return False
    expected = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
    return hmac.compare_digest(em, expected)


def verify_id_token(id_token: str, jwks: dict[str, Any], *, client_id: str, nonce: str | None,
                    now: float | None = None, leeway: float = 5.0) -> dict[str, Any]:
    """Signature (RS256 against OpenAI's JWKS), issuer, audience = issued client id, azp, exp / iat, nonce."""
    try:
        h64, p64, s64 = id_token.split(".")
        header = json.loads(b64url_decode(h64))
        claims = json.loads(b64url_decode(p64))
        sig = b64url_decode(s64)
    except (ValueError, json.JSONDecodeError) as e:
        raise SiwcError("invalid_id_token", f"malformed ({type(e).__name__})") from None
    if header.get("alg") != "RS256" or not header.get("kid"):
        raise SiwcError("invalid_id_token", "unexpected signing header")
    key = next((k for k in jwks.get("keys") or [] if k.get("kid") == header["kid"] and k.get("kty") == "RSA"), None)
    if key is None:
        raise SiwcError("invalid_id_token", "signing key not in JWKS")
    if not rs256_verify(f"{h64}.{p64}".encode(), sig, key):
        raise SiwcError("invalid_id_token", "bad signature")
    now = time.time() if now is None else now
    aud = claims.get("aud")
    auds = aud if isinstance(aud, list) else [aud]
    problems = []
    if claims.get("iss") != ISSUER:
        problems.append("iss")
    if client_id not in auds or (len(auds) > 1 and claims.get("azp") != client_id):
        problems.append("aud")
    if claims.get("azp") is not None and claims.get("azp") != client_id:
        problems.append("azp")
    if not isinstance(claims.get("exp"), (int, float)) or claims["exp"] < now - leeway:
        problems.append("exp")
    if not isinstance(claims.get("iat"), (int, float)) or claims["iat"] > now + leeway:
        problems.append("iat")
    if not isinstance(claims.get("sub"), str) or not claims["sub"]:
        problems.append("sub")
    if nonce is not None and claims.get("nonce") != nonce:
        problems.append("nonce")
    if problems:
        raise SiwcError("invalid_id_token", "claim check failed: " + ", ".join(problems))
    return claims


# ── loopback callback ──

@dataclass
class CallbackResult:
    code: str
    client_id: str


class CallbackServer:
    """One-shot ``127.0.0.1`` listener for ``/auth/callback``. Requests with a foreign Host, path, method or a wrong
    ``state`` are refused without consuming the pending attempt."""

    def __init__(self, state: str, saved_client_id: str | None = None, port: int = 0) -> None:
        self.state = state
        self.saved_client_id = saved_client_id
        self._port = port
        self._done = threading.Event()
        self.result: CallbackResult | None = None
        self.error: SiwcError | None = None
        self._srv: http.server.HTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self._port

    @property
    def redirect_uri(self) -> str:
        return f"http://127.0.0.1:{self._port}{CALLBACK_PATH}"

    def start(self) -> str:
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:  # never log the code
                pass

            def do_GET(self) -> None:  # noqa: N802
                outer._handle(self)

        self._srv = http.server.HTTPServer(("127.0.0.1", self._port), Handler)
        self._port = self._srv.server_address[1]
        self._thread = threading.Thread(target=self._srv.serve_forever, name="siwc-callback", daemon=True)
        self._thread.start()
        return self.redirect_uri

    def _reply(self, h: http.server.BaseHTTPRequestHandler, status: int, body: str) -> None:
        raw = body.encode()
        h.send_response(status)
        h.send_header("Content-Type", "text/html; charset=utf-8")
        h.send_header("Cache-Control", "no-store")
        h.send_header("Referrer-Policy", "no-referrer")
        h.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'")
        h.send_header("Content-Length", str(len(raw)))
        h.end_headers()
        h.wfile.write(raw)

    def _finish(self, result: CallbackResult | None = None, error: SiwcError | None = None) -> None:
        if self._done.is_set():
            return
        self.result, self.error = result, error
        self._done.set()

    def _handle(self, h: http.server.BaseHTTPRequestHandler) -> None:
        u = urlsplit(h.path)
        if (h.headers.get("Host") != f"127.0.0.1:{self._port}" or u.path != CALLBACK_PATH or self._done.is_set()):
            self._reply(h, 404, "Not found")
            return
        q = parse_qs(u.query, keep_blank_values=True)
        got = q.get("state") or []
        if len(got) != 1 or not hmac.compare_digest(got[0].encode(), self.state.encode()):
            self._reply(h, 400, "Invalid sign-in state. Return to the browser tab that started sign-in.")
            return
        self._reply(h, 200, "<!doctype html><meta charset=utf-8><title>PopOff</title><body style='font:17px "
                            "system-ui;max-width:32rem;margin:18vh auto'><h1>Return to PopOff</h1><p>PopOff is "
                            "finishing your ChatGPT sign-in. You can close this tab.</p>")
        if q.get("error"):
            self._finish(error=SiwcError(q["error"][0], html.escape((q.get("error_description") or [""])[0])))
            return
        iss = q.get("iss") or []
        codes, cids = q.get("code") or [], q.get("client_id") or []
        returned = cids[0] if len(cids) == 1 else None
        client_id = returned or self.saved_client_id
        if (len(codes) != 1 or not codes[0] or len(cids) > 1 or (iss and iss != [ISSUER]) or not client_id
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", client_id) or client_id == DYNAMIC_CLIENT
                or (self.saved_client_id and returned and returned != self.saved_client_id)):
            self._finish(error=SiwcError("registration_incomplete",
                                         "callback lacked a usable code / issued client_id (or iss mismatch)"))
            return
        self._finish(CallbackResult(codes[0], client_id))

    def wait(self, timeout: float) -> CallbackResult:
        if not self._done.wait(timeout):
            raise SiwcError("timeout", f"no browser callback within {timeout:.0f} s")
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result

    def close(self) -> None:
        if self._srv is not None:
            self._srv.shutdown()
            self._srv.server_close()
            self._srv = None


# ── credential storage (0600, atomic, refresh serialized with flock) ──

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AuthStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser()
        self.host_path = self.path.with_name(self.path.stem.replace("-auth", "") + "-host.json")
        self.lock_path = self.path.with_suffix(".lock")

    def _ensure_dir(self) -> None:
        if not self.path.parent.exists():
            self.path.parent.mkdir(parents=True, mode=0o700)

    def load(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError:
            return None

    @staticmethod
    def _write_private(path: Path, data: dict[str, Any]) -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise

    def save(self, record: dict[str, Any]) -> None:
        self._ensure_dir()
        self._write_private(self.path, record)

    def host_id(self) -> str:
        """The stable ``ext_agent_host_id`` for this host: created once, before the first sign-in, then reused."""
        try:
            hid = json.loads(self.host_path.read_text()).get("ext_agent_host_id")
            if isinstance(hid, str) and hid:
                return hid
        except FileNotFoundError:
            pass
        self._ensure_dir()
        hid = new_host_id()
        self._write_private(self.host_path, {"ext_agent_host_id": hid, "created_at": _now_iso()})
        return hid

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        self._ensure_dir()
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


# ── token endpoint ──

def _oauth_error(r: httpx.Response) -> SiwcError:
    try:
        d = r.json()
    except ValueError:
        d = {}
    err = d.get("error") if isinstance(d, dict) else None
    if isinstance(err, dict):
        code, msg = str(err.get("code") or err.get("type") or "http_error"), str(err.get("message") or "")
    else:
        code = str(err or f"http_{r.status_code}")
        msg = str(d.get("error_description") or d.get("detail") or "") if isinstance(d, dict) else ""
    return SiwcError(code, f"HTTP {r.status_code} {msg}".strip())


def token_request(http: httpx.Client, token_endpoint: str, form: dict[str, str]) -> dict[str, Any]:
    r = http.post(token_endpoint, data=form, headers={"accept": "application/json"})
    if r.status_code != 200:
        raise _oauth_error(r)
    d = r.json()
    if not isinstance(d, dict):
        raise SiwcError("invalid_token_response")
    return d


def apply_tokens(record: dict[str, Any], data: dict[str, Any], *, require_refresh: bool) -> dict[str, Any]:
    """Replace access token, expiry, scopes and the rotating refresh token together."""
    scope = data.get("scope") if isinstance(data.get("scope"), str) else " ".join(record.get("scopes") or [])
    scopes = sorted(scope.split())
    at, ttype, exp = data.get("access_token"), str(data.get("token_type") or ""), data.get("expires_in")
    if not isinstance(at, str) or not at or ttype.lower() != "bearer" or not isinstance(exp, (int, float)) or exp <= 0:
        raise SiwcError("invalid_token_response", "missing access_token / token_type / expires_in")
    rt = data.get("refresh_token")
    if (require_refresh or "offline_access" in scopes) and (not isinstance(rt, str) or not rt):
        raise SiwcError("invalid_token_response", "missing refresh_token")
    now = time.time()
    out = dict(record)
    out.update({"access_token": at, "refresh_token": rt, "token_type": "Bearer", "expires_in": int(exp),
                "expires_at": int(now + exp), "scopes": scopes, "plan_usage": PLAN_SCOPE in scopes,
                "saved_at": _now_iso()})
    if data.get("earliest_refresh_at") is not None:
        out["earliest_refresh_at"] = data["earliest_refresh_at"]
    if isinstance(data.get("id_token"), str) and data["id_token"]:
        out["id_token"] = data["id_token"]
    return out


def _http() -> httpx.Client:
    return httpx.Client(timeout=20.0, follow_redirects=False, headers={"user-agent": USER_AGENT})


def login(store: AuthStore, *, port: int = 0, timeout: float = 180.0, open_browser: bool = False, new: bool = False,
          reconsent: bool = False, http: httpx.Client | None = None, emit: Callable[[str], None] = print,
          browser: Callable[[str], Any] | None = None) -> dict[str, Any]:
    http = http or _http()
    prev = None if new else store.load()
    saved_cid = (prev or {}).get("client_id") or None
    host_id = store.host_id()
    disc = discover(http)
    state, nonce = random_value(), random_value()
    verifier, challenge = pkce_pair()
    srv = CallbackServer(state, saved_cid, port)
    redirect_uri = srv.start()
    try:
        url = authorize_url(disc["authorization_endpoint"], client_id=saved_cid or DYNAMIC_CLIENT,
                            redirect_uri=redirect_uri, state=state, nonce=nonce, challenge=challenge, host_id=host_id,
                            login_hint=str((prev or {}).get("email") or "") if saved_cid else "",
                            reconsent=reconsent)
        emit(("Re-authorize" if saved_cid else "Register") + f" PopOff with ChatGPT (listening on {redirect_uri}):")
        emit(url)
        if browser is not None:
            browser(url)
        elif open_browser:
            import webbrowser
            webbrowser.open(url)
        cb = srv.wait(timeout)
    finally:
        srv.close()
    base = dict(prev or {}) if saved_cid else {}
    base.update({"version": 1, "issuer": ISSUER, "client_id": cb.client_id, "ext_agent_host_id": host_id,
                 "agent_name": AGENT_NAME})
    if not saved_cid:  # keep the issued registration even if the one-time code exchange fails
        store.save({**base, "status": "registered", "saved_at": _now_iso()})
    data = token_request(http, disc["token_endpoint"], {
        "grant_type": "authorization_code", "client_id": cb.client_id, "code": cb.code, "code_verifier": verifier,
        "redirect_uri": redirect_uri, "resource": RESOURCE})
    if not isinstance(data.get("id_token"), str):
        raise SiwcError("invalid_id_token", "token response had no id_token")
    jwks = http.get(disc["jwks_uri"]).json()
    claims = verify_id_token(data["id_token"], jwks, client_id=cb.client_id, nonce=nonce)
    if prev and saved_cid and prev.get("subject") and claims["sub"] != prev["subject"]:
        raise SiwcError("account_mismatch", "this sign-in returned a different ChatGPT account")
    rec = apply_tokens(base, data, require_refresh=False)
    rec.update({"subject": claims["sub"], "email": claims.get("email", ""), "status": "connected"})
    store.save(rec)
    return rec


def refresh(store: AuthStore, *, http: httpx.Client | None = None, force: bool = False,
            min_valid_s: float = 300.0) -> dict[str, Any]:
    """Serialized (flock) refresh: re-reads the record under the lock so two processes never race a rotating
    refresh token. Sends the issued client id (never ``dynamic_agent_client``) and omits ``scope``."""
    http = http or _http()
    with store.locked():
        rec = store.load()
        if not rec or not rec.get("refresh_token"):
            raise SiwcError("not_signed_in", "no refresh token saved; run `login`")
        if not force and float(rec.get("expires_at") or 0) - time.time() > min_valid_s:
            return rec
        disc = discover(http)
        data = token_request(http, disc["token_endpoint"], {
            "grant_type": "refresh_token", "client_id": rec["client_id"], "refresh_token": rec["refresh_token"],
            "resource": RESOURCE})
        if isinstance(data.get("id_token"), str) and data["id_token"]:
            jwks = http.get(disc["jwks_uri"]).json()
            claims = verify_id_token(data["id_token"], jwks, client_id=rec["client_id"], nonce=None)
            if rec.get("subject") and claims["sub"] != rec["subject"]:
                raise SiwcError("account_mismatch", "refreshed identity does not match this registration")
        new = apply_tokens(rec, data, require_refresh=True)
        store.save(new)
        return new


def logout(store: AuthStore, *, http: httpx.Client | None = None) -> bool:
    """Revoke the renewable session (refresh token), then clear tokens locally. Keeps the issued client id, account
    identity and host id for the next sign-in. Returns whether remote revocation was confirmed (HTTP 200)."""
    http = http or _http()
    with store.locked():
        rec = store.load()
        if not rec:
            return True
        confirmed = not rec.get("refresh_token")
        if rec.get("refresh_token"):
            try:
                endpoint = discover(http)["revocation_endpoint"]
                for attempt in range(2):
                    r = http.post(endpoint, data={"token": rec["refresh_token"], "token_type_hint": "refresh_token",
                                                  "client_id": rec["client_id"]})
                    if r.status_code == 200:
                        confirmed = True
                        break
                    if r.status_code < 500 or attempt:
                        break
                    time.sleep(0.3)
            except (httpx.HTTPError, SiwcError):
                confirmed = False
        for k in ("access_token", "refresh_token", "id_token", "expires_at", "expires_in", "earliest_refresh_at"):
            rec.pop(k, None)
        rec.update({"status": "signed_out", "saved_at": _now_iso()})
        store.save(rec)
        return confirmed


# ── bench arms ──

@dataclass(frozen=True)
class Arm:
    id: str
    route: str  # siwc | platform | anthropic
    tier: str | None = None  # None: field omitted (route default)

    def __post_init__(self) -> None:
        check_tier(self.tier)
        if self.route not in ("siwc", "platform", "anthropic"):
            raise ValueError(f"unknown route {self.route!r}")


def make_arms(siwc_priority: bool = True, siwc_default_explicit: bool = True) -> list[Arm]:
    arms = [Arm("siwc-default", "siwc", "default" if siwc_default_explicit else None)]
    if siwc_priority:
        arms.append(Arm("siwc-priority", "siwc", "priority"))
    arms += [Arm("platform-default", "platform", "default"), Arm("platform-priority", "platform", "priority"),
             Arm("haiku", "anthropic")]
    return arms


def openai_body(base: dict[str, Any], arm: Arm, effort: str) -> dict[str, Any]:
    """The Responses body for either OpenAI route: SIWC's preview rules applied identically to both."""
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {EFFORTS}")
    p = {k: v for k, v in base.items() if k not in SIWC_UNSUPPORTED and k != "service_tier"}
    p.update({"model": MODEL, "reasoning": {"effort": effort}, "store": False, "stream": True})
    if arm.tier is not None:
        p["service_tier"] = check_tier(arm.tier)
    for item in p.get("input") or []:
        if isinstance(item, dict) and item.get("role") == "system":
            raise ValueError("system-role input items are rejected on SIWC: use `instructions`")
    return guard_payload(p)


# ── SSE accumulators ──

def _usage_fields(u: dict[str, Any] | None) -> dict[str, int]:
    u = u or {}
    return {"in_tok": int(u.get("input_tokens") or 0),
            "cached_tok": int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0),
            "out_tok": int(u.get("output_tokens") or 0),
            "reasoning_tok": int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)}


class OpenAIStream:
    """Responses API SSE: text deltas, the echoed ``service_tier``, usage incl. reasoning tokens, terminal state."""

    def __init__(self, t0: float | None = None) -> None:
        self.t0 = time.perf_counter() if t0 is None else t0
        self.parts: list[str] = []
        self.first_event_ms: float | None = None
        self.first_token_ms: float | None = None
        self.completed = False
        self.status = ""
        self.service_tier = ""
        self.usage: dict[str, int] = _usage_fields(None)
        self.error_code = ""
        self.error_msg = ""

    @property
    def text(self) -> str:
        return "".join(self.parts)

    def on_event(self, name: str, obj: dict[str, Any]) -> None:
        now = (time.perf_counter() - self.t0) * 1000
        if self.first_event_ms is None:
            self.first_event_ms = now
        typ = str(obj.get("type") or name)
        resp = obj.get("response") if isinstance(obj.get("response"), dict) else None
        if resp is not None:
            if resp.get("service_tier"):
                self.service_tier = str(resp["service_tier"])
            if resp.get("status"):
                self.status = str(resp["status"])
        if typ == "response.output_text.delta":
            d = obj.get("delta")
            if isinstance(d, str) and d:
                if self.first_token_ms is None:
                    self.first_token_ms = now
                self.parts.append(d)
        elif typ == "response.completed" and resp is not None:
            self.completed = True
            self.usage = _usage_fields(resp.get("usage"))
        elif typ == "response.failed":
            err = (resp or {}).get("error") or {}
            self.error_code = str(err.get("code") or "response_failed")
            self.error_msg = str(err.get("message") or "")
            if resp is not None and resp.get("usage"):
                self.usage = _usage_fields(resp.get("usage"))
        elif typ == "response.incomplete":
            reason = ((resp or {}).get("incomplete_details") or {}).get("reason") or ""
            self.error_code = f"incomplete:{reason}" if reason else "incomplete"
            if resp is not None and resp.get("usage"):
                self.usage = _usage_fields(resp.get("usage"))
        elif typ == "error":
            err = obj.get("error") if isinstance(obj.get("error"), dict) else obj
            self.error_code = str(err.get("code") or err.get("type") or "error")
            self.error_msg = str(err.get("message") or "")


class AnthropicStream:
    def __init__(self, t0: float | None = None) -> None:
        self.t0 = time.perf_counter() if t0 is None else t0
        self.parts: list[str] = []
        self.first_event_ms: float | None = None
        self.first_token_ms: float | None = None
        self.completed = False
        self.stop_reason = ""
        self.service_tier = ""
        self.raw_usage: dict[str, Any] = {}
        self.error_code = ""
        self.error_msg = ""

    @property
    def text(self) -> str:
        return "".join(self.parts)

    def on_event(self, name: str, obj: dict[str, Any]) -> None:
        now = (time.perf_counter() - self.t0) * 1000
        if self.first_event_ms is None:
            self.first_event_ms = now
        typ = str(obj.get("type") or name)
        if typ == "message_start":
            u = (obj.get("message") or {}).get("usage")
            if isinstance(u, dict):
                self.raw_usage.update(u)
                if u.get("service_tier"):
                    self.service_tier = str(u["service_tier"])
        elif typ == "content_block_delta":
            d = obj.get("delta") or {}
            if d.get("type") == "text_delta" and d.get("text"):
                if self.first_token_ms is None:
                    self.first_token_ms = now
                self.parts.append(str(d["text"]))
        elif typ == "message_delta":
            if (obj.get("delta") or {}).get("stop_reason"):
                self.stop_reason = str(obj["delta"]["stop_reason"])
            self.raw_usage.update({k: v for k, v in (obj.get("usage") or {}).items() if v is not None})
        elif typ == "message_stop":
            self.completed = True
        elif typ == "error":
            err = obj.get("error") or {}
            self.error_code = str(err.get("type") or "error")
            self.error_msg = str(err.get("message") or "")


def parse_error_body(text: str) -> tuple[str, str, str]:
    """(code, param, message) from an error reply: a Responses ``{"error": {...}}`` object or a direct-admission
    ``{"detail": "..."}`` body (docs: treat ``detail`` as diagnostic text). Tolerates bodies cut short."""
    i = text.find("{")
    if i >= 0:
        try:
            d = json.loads(text[i:])
            if isinstance(d, dict):
                err = d.get("error")
                if isinstance(err, dict):
                    return str(err.get("code") or err.get("type") or ""), str(err.get("param") or ""), \
                        str(err.get("message") or "")
                if isinstance(err, str):
                    return err, "", str(d.get("error_description") or "")
                if "detail" in d:
                    return "", "", str(d["detail"])
        except json.JSONDecodeError:
            pass
    def grab(k: str) -> str:
        m = re.search(rf'"{k}"\s*:\s*"([^"]*)"', text)
        return m.group(1) if m else ""
    return grab("code"), grab("param"), grab("message") or grab("detail")


# ── tasks ──

@dataclass(frozen=True)
class PlannerCase:
    id: str
    text: str
    expect: str  # "|"-separated outcome categories (see plan_outcome)
    snap: str = ""  # corpus snapshot: attach its 1280 px frame (+ its AT-SPI UI list when ui=True)
    ui: bool = True


VISION_PLANNER_CASES = [
    PlannerCase("pv-canvas-eraser", "switch to the eraser", "click", "chrome-canvas", ui=False),
    PlannerCase("pv-blender-play", "press play", "click|key", "blender", ui=False),
    PlannerCase("pv-calc-7", "press seven", "click", "qt-omacalc"),
    PlannerCase("pv-form-save", "save my changes", "click", "chrome-form"),
]


def plan_outcome(plan: Any) -> str:
    """The category a plan resolves to: ``ignored``, ``confirm`` (any destructive step: PopOff asks first),
    ``say`` (an answer with no steps), ``fast:<path>`` or the first step's op."""
    if plan.ignore:
        return "ignored"
    if any(s.destructive for s in plan.steps):
        return "confirm"
    if not plan.steps:
        return "say" if plan.say else "none"
    s = plan.steps[0]
    return f"fast:{s.fast}" if s.op == "fast" else s.op


@dataclass
class Task:
    id: str
    kind: str  # planner | ground
    app: str
    prompt: str = ""  # planner: the full PopOff user prompt
    images: list[Any] = field(default_factory=list)  # planner: Frames
    expect: str = ""
    vtask: Any = None  # ground: tasks.VisionTask
    snap: Any = None  # ground: corpus Snapshot


def planner_tasks(snaps: dict[str, Any]) -> list[Task]:
    from ..brain.brain import DeskContext, VoiceBrain, Win
    from ..brain.llm import BrainLLM
    from ..brain.perceive import Perception, compact_ui
    from ..brain.spend import SpendMeter
    from ..core.bus import EventBus
    from ..core.types import GRect
    from ..models.creds import KeyStore
    from ..models.http import Transport
    from .smoke import RecordingDesk, _brain_cases

    brain = VoiceBrain(RecordingDesk(), BrainLLM(KeyStore(), Transport()), EventBus(), SpendMeter(0.0))
    out: list[Task] = []
    for i, (text, ctx, expect) in enumerate(_brain_cases()):
        brain.last_target = (("list item 'notes.md'", GRect(120, 340, 600, 28))
                             if text.startswith("no, the one below") else None)
        app = ctx.active.cls if ctx.active else ""
        out.append(Task(f"pt-{i:02d}", "planner", app, brain.prompt(ctx, text, 1, []), expect=expect))
    brain.last_target = None
    for c in VISION_PLANNER_CASES:
        s = snaps.get(c.snap)
        if s is None:
            continue
        win = Win(s.client.get("cls", ""), s.client.get("title", ""), "1")
        cands = s.candidates if c.ui else []
        per = Perception(ui=compact_ui(cands) if cands else [], ui_count=len(cands),
                         images=[("the active window", s.frame)])
        prompt = brain.prompt(DeskContext(win, "DP-3", [win]), c.text, 1, [], per)
        out.append(Task(c.id, "planner", c.snap, prompt, [s.frame], c.expect))
    return out


def ground_tasks(snaps: dict[str, Any], n: int, seed: int) -> list[Task]:
    from .tasks import VISION_TASKS
    avail = [v for v in VISION_TASKS if v.snap in snaps]
    rng = random.Random(seed)
    by_snap: dict[str, list[Any]] = {}
    for v in avail:
        by_snap.setdefault(v.snap, []).append(v)
    for vs in by_snap.values():
        rng.shuffle(vs)
    picked: list[Any] = []
    while len(picked) < min(n, len(avail)):  # round-robin across apps so every toolkit is covered
        for vs in by_snap.values():
            if vs and len(picked) < n:
                picked.append(vs.pop())
    return [Task(f"g-{v.id}", "ground", v.snap, vtask=v, snap=snaps[v.snap]) for v in picked]


# ── pricing / budget ──

@dataclass
class Prices:
    priority_mult: float = 2.0  # assumption: Platform priority = 2x default list price (override with --priority-mult)

    def openai(self, tier_echo: str, tier_req: str | None, u: dict[str, int]) -> float:
        from ..models.registry import get
        p = get("openai-gpt-6.1-terra").price
        base = p.usd(u["in_tok"], u["cached_tok"], u["out_tok"])
        tier = tier_echo or tier_req or "default"
        return base * (self.priority_mult if tier == "priority" else 1.0)

    def openai_worst(self, est_in: int, tier: str | None, out_cap: int = 2000) -> float:
        from ..models.registry import get
        return get("openai-gpt-6.1-terra").price.usd(est_in, 0, out_cap) * (
            self.priority_mult if tier == "priority" else 1.0)


class CapReached(RuntimeError):
    pass


@dataclass
class Budget:
    cap: float
    spent: float = 0.0

    def reserve(self, worst: float) -> None:
        if self.spent + worst > self.cap:
            raise CapReached(f"next call could pass the ${self.cap:.2f} cap (spent ${self.spent:.4f})")

    def charge(self, usd: float) -> None:
        self.spent += usd


# ── the caller ──

class SiwcSession:
    def __init__(self, store: AuthStore) -> None:
        self.store = store
        self._rec: dict[str, Any] | None = None

    def token(self) -> str:
        from ..models.creds import Secret
        rec = self._rec or self.store.load()
        if not rec or not rec.get("access_token"):
            raise SiwcError("not_signed_in", "run `login` first")
        if not rec.get("plan_usage"):
            raise SiwcError("plan_usage_disabled", f"granted scopes lack {PLAN_SCOPE}; `login --reconsent`")
        if float(rec.get("expires_at") or 0) - time.time() < 120:
            rec = refresh(self.store, min_valid_s=120)
        self._rec = rec
        for k in ("access_token", "refresh_token", "id_token"):
            if rec.get(k):
                Secret(str(rec[k]), "siwc")  # registers the value for redact() and the row leak scan
        return str(rec["access_token"])


class Caller:
    def __init__(self, transport: Any, effort: str, prices: Prices, siwc: SiwcSession | None,
                 keys: Any = None) -> None:
        from ..brain.llm import BrainLLM
        from ..models.creds import KeyStore
        from ..models.grounders import Grounder
        from ..models.registry import get
        self.t = transport
        self.effort = effort
        self.prices = prices
        self.siwc = siwc
        self.keys = keys or KeyStore()
        self.llm = BrainLLM(self.keys, transport)
        self.g_openai = Grounder(get("openai-gpt-6.1-terra"), self.keys, transport)
        self.g_haiku = Grounder(get("claude-haiku-5-5"), self.keys, transport)

    def headers(self, arm: Arm) -> dict[str, str]:
        if arm.route == "siwc":
            assert self.siwc is not None
            return {"authorization": f"Bearer {self.siwc.token()}", "user-agent": USER_AGENT}
        if arm.route == "platform":
            k = self.keys.get("openai")
            if k is None:
                raise SiwcError("no_key", "no OpenAI Platform key")
            return {"authorization": f"Bearer {k.reveal()}", "user-agent": USER_AGENT}
        k = self.keys.get("anthropic")
        if k is None:
            raise SiwcError("no_key", "no Anthropic key")
        return {"x-api-key": k.reveal(), "anthropic-version": "2023-06-01"}

    @staticmethod
    def url(arm: Arm) -> str:
        from ..models.registry import ANTHROPIC
        return f"{ANTHROPIC}/messages" if arm.route == "anthropic" else RESPONSES_URL

    # payloads (PopOff's real builders; only transport-level fields change)
    def tiny_body(self, arm: Arm) -> dict[str, Any]:
        if arm.route == "anthropic":
            return {"model": "claude-haiku-5-5", "max_tokens": 8, "thinking": {"type": "disabled"}, "stream": True,
                    "messages": [{"role": "user", "content": "Reply with exactly: ok"}]}
        return openai_body({"instructions": "Reply with exactly: ok",
                            "input": [{"role": "user", "content": "ok?"}]}, arm, self.effort)

    def planner_body(self, arm: Arm, task: Task, schema: bool = True) -> dict[str, Any]:
        from ..brain.llm import HAIKU, SYSTEM
        from ..brain.plan import PLAN_SCHEMA
        if arm.route == "anthropic":
            return self.llm.payload(HAIKU, task.prompt, images=task.images or None, stream=True)
        content: list[dict[str, Any]] = [
            {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(f.jpeg).decode(),
             "detail": "original"} for f in task.images]
        content.append({"type": "input_text", "text": task.prompt})
        base: dict[str, Any] = {"instructions": SYSTEM, "input": [{"role": "user", "content": content}]}
        if schema:
            base["text"] = {"format": {"type": "json_schema", "name": "popoff_plan", "schema": PLAN_SCHEMA,
                                       "strict": False}}
        return openai_body(base, arm, self.effort)

    def ground_body(self, arm: Arm, task: Task) -> dict[str, Any]:
        if arm.route == "anthropic":
            return {**self.g_haiku.build(task.vtask.instruction, task.snap.frame), "stream": True}
        return openai_body(self.g_openai.build(task.vtask.instruction, task.snap.frame), arm, self.effort)

    def est_in(self, task: Task | None) -> int:
        if task is None:
            return 200
        imgs = len(task.images) if task.kind == "planner" else 1
        return len(task.prompt) // 3 + 4500 * (task.kind == "planner") + 3000 * imgs + 400

    def worst(self, arm: Arm, task: Task | None) -> float:
        if arm.route == "siwc":
            return 0.0  # ChatGPT plan usage: no API spend
        if arm.route == "platform":
            return self.prices.openai_worst(self.est_in(task), arm.tier)
        from ..brain.llm import HAIKU
        return HAIKU.usd(self.est_in(task), 0, 0, 1024, write_1h=2000)

    def call(self, arm: Arm, body: dict[str, Any], stall_s: float = 20.0) -> dict[str, Any]:
        """One streamed call. ``hdr_ms`` = headers, ``first_ms`` = first text token, ``total_ms`` = terminal event,
        all from request send (the JSON-encode time inside the transport is subtracted from first_ms)."""
        from ..models.http import ProviderError, stall_timeout
        guard_payload(body)
        url, hdrs = self.url(arm), self.headers(arm)
        self.t.warm_if_stale(url, {}, 30.0)  # TLS + HTTP/2 only: never send a credential to the host root
        acc: OpenAIStream | AnthropicStream = AnthropicStream() if arm.route == "anthropic" else OpenAIStream()
        out: dict[str, Any] = {"ok": False, "status": 200, "error": "", "error_code": "", "error_param": ""}
        try:
            acc.t0 = time.perf_counter()
            _ev, hdr, total = self.t.post_sse(url, hdrs, body, on_event=acc.on_event, timeout=stall_timeout(stall_s))
            mine = (time.perf_counter() - acc.t0) * 1000
            skew = max(0.0, mine - total)
            out.update(hdr_ms=round(hdr, 1), total_ms=round(total, 1),
                       first_ms=round(acc.first_token_ms - skew, 1) if acc.first_token_ms is not None else None)
        except ProviderError as e:
            code, param, _msg = parse_error_body(str(e))
            out.update(status=e.status, error=str(e)[:300], error_code=code or e.kind or "error", error_param=param,
                       timeout=e.kind == "timeout")
        out["text"] = acc.text
        out["tier_echo"] = acc.service_tier
        if isinstance(acc, OpenAIStream):
            out.update(acc.usage)
            if acc.error_code:
                out.update(error_code=acc.error_code, error=acc.error_msg[:300] or acc.error_code)
            out["ok"] = acc.completed and not acc.error_code and not out["error"]
        else:
            from ..brain.llm import HAIKU
            u = acc.raw_usage
            cached = int(u.get("cache_read_input_tokens") or 0)
            out.update(in_tok=int(u.get("input_tokens") or 0) + cached + int(u.get("cache_creation_input_tokens") or 0),
                       cached_tok=cached, out_tok=int(u.get("output_tokens") or 0), reasoning_tok=0)
            out["usd_anthropic"] = self.llm._usage(HAIKU, {"usage": u}, 0, 0).usd if u else 0.0
            if acc.error_code:
                out.update(error_code=acc.error_code, error=acc.error_msg[:300] or acc.error_code)
            out["ok"] = acc.completed and not acc.error_code and not out["error"]
        return out

    def cost(self, arm: Arm, res: dict[str, Any], worst: float) -> tuple[float, float]:
        """(billed API USD, list-price USD). SIWC bills the ChatGPT plan, so its API spend is 0."""
        if arm.route == "anthropic":
            usd = float(res.get("usd_anthropic") or 0.0)
            if not usd and res.get("timeout"):
                usd = worst
            return usd, usd
        lst = self.prices.openai(res.get("tier_echo", ""), arm.tier, {k: int(res.get(k) or 0) for k in
                                                                      ("in_tok", "cached_tok", "out_tok")})
        if arm.route == "siwc":
            return 0.0, lst
        if not lst and res.get("timeout"):
            return worst, worst
        return lst, lst


def score(task: Task, text: str, caller: Caller) -> tuple[bool, Any, str]:
    """(correct, prediction, parse error)."""
    from ..brain.plan import PlanError, parse_plan
    from ..core.types import Usage
    from ..models.grounders import extract_json
    from ..models.http import ProviderError
    try:
        if task.kind == "planner":
            got = plan_outcome(parse_plan(extract_json(text)))
            return got in task.expect.split("|"), got, ""
        g = caller.g_haiku._grounding(text, Usage(), task.snap.frame)  # pixel_xyxy parse, same for both models
        v = task.vtask
        if v.is_none:
            return not g.found, None, ""
        gt = v.target(task.snap)
        hit = bool(g.found and g.bbox is not None and gt.contains(g.bbox.center))
        return hit, g.bbox.as_list() if g.bbox else None, ""
    except (ProviderError, PlanError, ValueError, TypeError, KeyError) as e:
        return False, None, f"{type(e).__name__}: {str(e)[:120]}"


def _check_no_secrets(line: str) -> None:
    from ..models.creds import loaded_secret_values
    if any(v in line for v in loaded_secret_values() if len(v) >= 8):
        raise RuntimeError("secret material in a bench row; aborting")


# ── probe ──

def probe(store: AuthStore, out: Path, effort: str, full: bool, snaps: dict[str, Any] | None,
          emit: Callable[[str], None] = print) -> dict[str, Any]:
    from ..models.creds import KeyStore
    from ..models.http import Transport
    out.mkdir(parents=True, exist_ok=True)
    t = Transport(timeout=30.0)
    sess = SiwcSession(store)
    caller = Caller(t, effort, Prices(), sess, KeyStore())
    arms = [Arm("siwc-omit", "siwc", None), Arm("siwc-default", "siwc", "default"),
            Arm("siwc-priority", "siwc", "priority"), Arm("platform-default", "platform", "default"),
            Arm("platform-priority", "platform", "priority"), Arm("haiku", "anthropic")]
    rep: dict[str, Any] = {"at": _now_iso(), "model": MODEL, "effort": effort, "arms": {}}
    with _http() as http:
        try:
            r = http.get(MODELS_URL, headers={"authorization": f"Bearer {sess.token()}", "accept": "application/json"})
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            models = body.get("models") if isinstance(body, dict) else None
            listed = [m for m in models or [] if isinstance(m, dict) and m.get("slug") == MODEL]
            rep["siwc_models"] = {"status": r.status_code, "count": len(models or []),
                                  "terra": listed[0] if listed else None,
                                  "slugs": [m.get("slug") for m in models or [] if isinstance(m, dict)
                                            and m.get("visibility") == "list"][:40]}
        except (SiwcError, httpx.HTTPError, ValueError) as e:
            rep["siwc_models"] = {"error": str(e)[:200]}
        k = caller.keys.get("openai")
        if k is not None:
            r = http.get(f"{MODELS_URL}/{MODEL}", headers={"authorization": f"Bearer {k.reveal()}"})
            rep["platform_model"] = {"status": r.status_code}
    budget = Budget(0.05)
    for arm in arms:
        res: dict[str, Any] = {}
        try:
            worst = caller.worst(arm, None)
            budget.reserve(worst)
            res = caller.call(arm, caller.tiny_body(arm))
            budget.charge(caller.cost(arm, res, worst)[0])
        except (SiwcError, CapReached) as e:
            res = {"ok": False, "error": str(e)[:200]}
        keep = {k: res.get(k) for k in ("ok", "status", "error_code", "error_param", "error", "tier_echo", "in_tok",
                                        "cached_tok", "out_tok", "reasoning_tok", "hdr_ms", "first_ms", "total_ms")}
        keep["text"] = (res.get("text") or "")[:40]
        rep["arms"][arm.id] = keep
        emit(f"{arm.id:18s} ok={keep['ok']!s:5s} tier_echo={keep['tier_echo'] or '-':9s} "
             f"status={keep['status']} code={keep['error_code'] or '-'} param={keep['error_param'] or '-'} "
             f"out={keep['out_tok']} reasoning={keep['reasoning_tok']} total={keep['total_ms']}")
    if full and snaps:
        pt = planner_tasks(snaps)
        gt = ground_tasks(snaps, 1, 7)
        rep["full"] = {}
        for arm in (a for a in arms if a.id != "siwc-omit"):
            for task in (pt[0], gt[0]):
                try:
                    body = caller.planner_body(arm, task) if task.kind == "planner" else caller.ground_body(arm, task)
                    worst = caller.worst(arm, task)
                    budget.reserve(worst)
                    res = caller.call(arm, body)
                    budget.charge(caller.cost(arm, res, worst)[0])
                    ok, pred, perr = score(task, res.get("text", ""), caller)
                except (SiwcError, CapReached) as e:
                    res, ok, pred, perr = {"ok": False, "error": str(e)[:200]}, False, None, ""
                rep["full"][f"{arm.id}/{task.kind}"] = {"ok": res.get("ok"), "correct": ok, "pred": pred,
                                                        "parse_error": perr, "error_code": res.get("error_code"),
                                                        "error_param": res.get("error_param"),
                                                        "tier_echo": res.get("tier_echo"),
                                                        "total_ms": res.get("total_ms")}
                emit(f"  full {arm.id}/{task.kind}: {rep['full'][f'{arm.id}/{task.kind}']}")
    rep["api_spend_usd"] = round(budget.spent, 6)
    line = json.dumps(rep, indent=1)
    _check_no_secrets(line)
    (out / "probe.json").write_text(line)
    t.close()
    return rep


# ── run ──

def run(store: AuthStore, out: Path, *, reps: int, cap: float, effort: str, n_ground: int, seed: int,
        warmups: int, priority_mult: float, arms: list[Arm] | None = None, schema: bool = True,
        planner: bool = True, ground: bool = True, corpus: Path = CORPUS,
        emit: Callable[[str], None] = print) -> Path:
    from ..models.creds import KeyStore
    from ..models.http import Transport
    from .corpus import load
    out.mkdir(parents=True, exist_ok=True)
    if arms is None:
        pr = json.loads((out / "probe.json").read_text()) if (out / "probe.json").exists() else {}
        pa = pr.get("arms") or {}
        explicit = (pa.get("siwc-default") or {}).get("ok", True) or not (pa.get("siwc-omit") or {}).get("ok")
        arms = make_arms(siwc_priority=(pa.get("siwc-priority") or {}).get("ok", True),
                         siwc_default_explicit=bool(explicit))
        if pa:
            emit(f"arms from probe.json: {[a.id + ('' if a.tier else '(tier omitted)') for a in arms]}")
    snaps = load(corpus)
    tasks = (planner_tasks(snaps) if planner else []) + (ground_tasks(snaps, n_ground, seed) if ground else [])
    rng = random.Random(seed)
    rounds = [(task, rep) for task in tasks for rep in range(reps)]
    rng.shuffle(rounds)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out / f"rows-{run_id}.jsonl"
    t = Transport(timeout=30.0)
    caller = Caller(t, effort, Prices(priority_mult), SiwcSession(store) if any(a.route == "siwc" for a in arms)
                    else None, KeyStore())
    budget = Budget(cap)
    disabled: dict[str, str] = {}
    stop = ""
    emit(f"run {run_id}: {len(tasks)} tasks x {reps} reps = {len(rounds)} paired rounds, arms "
         f"{[a.id for a in arms]}, effort={effort}, cap ${cap:.2f}")

    def disable_on(arm: Arm, res: dict[str, Any]) -> None:
        code, st = res.get("error_code") or "", res.get("status")
        if code in ("subscription_sharing_unsupported_capability", "subscription_sharing_user_not_eligible",
                    "subscription_sharing_usage_limit_exceeded", "subscription_sharing_route_not_supported",
                    "subscription_sharing_invalid_user", "chatpass_v2_scope_not_authorized",
                    "chatpass_v2_invalid_authorization_context", "model_not_found") or st in (401, 403, 404):
            disabled[arm.id] = f"{st} {code} {res.get('error_param') or ''}".strip()
            emit(f"  disabling {arm.id}: {disabled[arm.id]}")

    with path.open("w") as f:
        for arm in arms:  # discarded warm-ups: TLS/H2 + model routing
            for _ in range(warmups):
                try:
                    worst = caller.worst(arm, None)
                    budget.reserve(worst)
                    res = caller.call(arm, caller.tiny_body(arm))
                    budget.charge(caller.cost(arm, res, worst)[0])
                    if not res["ok"]:
                        disable_on(arm, res)
                except SiwcError as e:
                    disabled[arm.id] = str(e)
                    emit(f"  disabling {arm.id}: {e}")
                except CapReached as e:
                    stop = str(e)
        for ri, (task, rep) in enumerate(rounds):
            if stop:
                break
            order = [a for a in arms if a.id not in disabled]
            rng.shuffle(order)
            for pos, arm in enumerate(order):
                try:
                    body = (caller.planner_body(arm, task, schema) if task.kind == "planner"
                            else caller.ground_body(arm, task))
                    worst = caller.worst(arm, task)
                    budget.reserve(worst)
                    res = caller.call(arm, body)
                except CapReached as e:
                    stop = str(e)
                    break
                except SiwcError as e:
                    disabled[arm.id] = str(e)
                    emit(f"  disabling {arm.id}: {e}")
                    continue
                billed, lst = caller.cost(arm, res, worst)
                budget.charge(billed)
                correct, pred, perr = score(task, res.get("text", ""), caller) if res["ok"] else (False, None, "")
                row = {"run": run_id, "round": ri, "rep": rep, "pos": pos, "task": task.id, "kind": task.kind,
                       "app": task.app, "arm": arm.id, "route": arm.route, "tier_req": arm.tier or "",
                       "tier_echo": res.get("tier_echo") or "", "effort": effort if arm.route != "anthropic" else "",
                       "model": MODEL if arm.route != "anthropic" else "claude-haiku-5-5", "ok": res["ok"],
                       "correct": correct, "pred": pred, "expect": task.expect, "parse_error": perr,
                       "hdr_ms": res.get("hdr_ms"), "first_ms": res.get("first_ms"), "total_ms": res.get("total_ms"),
                       "in_tok": res.get("in_tok", 0), "cached_tok": res.get("cached_tok", 0),
                       "out_tok": res.get("out_tok", 0), "reasoning_tok": res.get("reasoning_tok", 0),
                       "usd": round(billed, 7), "list_usd": round(lst, 7), "status": res.get("status"),
                       "error_code": res.get("error_code", ""), "error_param": res.get("error_param", ""),
                       "error": res.get("error", "")}
                line = json.dumps(row)
                _check_no_secrets(line)
                f.write(line + "\n")
                f.flush()
                if not res["ok"]:
                    disable_on(arm, res)
            if ri % 5 == 4:
                emit(f"  round {ri + 1}/{len(rounds)}  API spend ${budget.spent:.4f}")
    t.close()
    emit(f"done: {path}  API spend ${budget.spent:.4f}" + (f"  (stopped: {stop})" if stop else "")
         + (f"  disabled: {disabled}" if disabled else ""))
    return path


# ── summarize ──

def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def boot_median_ci(diffs: list[float], n: int = 4000, seed: int = 7) -> tuple[float, float, float]:
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return statistics.median(diffs), meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def _fmt(x: float | None) -> str:
    return "—" if x is None or x != x else f"{x:.0f}"


def summarize(rows: list[dict[str, Any]]) -> str:
    arms = sorted({r["arm"] for r in rows}, key=lambda a: (a == "haiku", a))
    lines = ["| Kind | Arm | n ok/total | Correct | First token p50 / p90 / p95 ms | Complete p50 / p90 / p95 ms | "
             "Tier echoed | Mean reasoning tok | API $ | List $ |", "|---|---|---:|---:|---|---|---|---:|---:|---:|"]
    for kind in ("planner", "ground"):
        for arm in arms:
            rs = [r for r in rows if r["arm"] == arm and r["kind"] == kind]
            if not rs:
                continue
            ok = [r for r in rs if r["ok"]]
            ft = [r["first_ms"] for r in ok if r.get("first_ms") is not None]
            tt = [r["total_ms"] for r in ok if r.get("total_ms") is not None]
            tiers: dict[str, int] = {}
            for r in ok:
                tiers[r.get("tier_echo") or "-"] = tiers.get(r.get("tier_echo") or "-", 0) + 1
            rt = statistics.mean([r.get("reasoning_tok") or 0 for r in ok]) if ok else 0.0
            lines.append(f"| {kind} | {arm} | {len(ok)}/{len(rs)} | {sum(r['correct'] for r in ok)}/{len(ok)} | "
                         f"{_fmt(_pct(ft, .5))} / {_fmt(_pct(ft, .9))} / {_fmt(_pct(ft, .95))} | "
                         f"{_fmt(_pct(tt, .5))} / {_fmt(_pct(tt, .9))} / {_fmt(_pct(tt, .95))} | "
                         f"{', '.join(f'{k} {v}' for k, v in sorted(tiers.items()))} | {rt:.0f} | "
                         f"{sum(r['usd'] for r in rs):.4f} | {sum(r['list_usd'] for r in rs):.4f} |")
    pairs = [(a, "haiku") for a in arms if a != "haiku"]
    for x, y in (("siwc-default", "platform-default"), ("siwc-priority", "platform-priority"),
                 ("platform-priority", "platform-default"), ("siwc-priority", "siwc-default")):
        if x in arms and y in arms:
            pairs.append((x, y))
    lines += ["", "Paired median difference (A − B; negative = A faster), 95% bootstrap CI:", "",
              "| Kind | A vs B | Metric | n pairs | Median diff ms | 95% CI | A faster |", "|---|---|---|---:|---:|---|---:|"]
    idx: dict[tuple[str, int, str], dict[str, Any]] = {}
    for r in rows:
        if r["ok"]:
            idx[(r["run"], r["round"], r["arm"])] = r
    keys = sorted({(r["run"], r["round"], r["kind"]) for r in rows})
    for kind in ("planner", "ground"):
        for a, b in pairs:
            for metric in ("first_ms", "total_ms"):
                d = []
                for run_id, rnd, k in keys:
                    ra, rb = idx.get((run_id, rnd, a)), idx.get((run_id, rnd, b))
                    if k == kind and ra and rb and ra.get(metric) is not None and rb.get(metric) is not None:
                        d.append(ra[metric] - rb[metric])
                if len(d) < 3:
                    continue
                med, lo, hi = boot_median_ci(d)
                lines.append(f"| {kind} | {a} vs {b} | {metric.replace('_ms', '')} | {len(d)} | {med:+.0f} | "
                             f"{lo:+.0f} to {hi:+.0f} | {sum(x < 0 for x in d)}/{len(d)} |")
    errs: dict[tuple[str, str], int] = {}
    for r in rows:
        if not r["ok"]:
            key = (r["arm"], f"{r.get('status')} {r.get('error_code') or ''} {r.get('error_param') or ''}".strip())
            errs[key] = errs.get(key, 0) + 1
    if errs:
        lines += ["", "Errors:", ""] + [f"- {a}: {e} ×{n}" for (a, e), n in sorted(errs.items())]
    lines += ["", f"Rows: {len(rows)}; API spend ${sum(r['usd'] for r in rows):.4f} (SIWC arms bill the ChatGPT "
                  f"plan: API $0, list-price equivalent shown)."]
    return "\n".join(lines)


def load_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        rows += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return rows


# ── CLI ──

def _status_line(rec: dict[str, Any] | None) -> str:
    if not rec:
        return "not registered"
    left = float(rec.get("expires_at") or 0) - time.time()
    return (f"status={rec.get('status')} client_id={rec.get('client_id')} email={rec.get('email', '')} "
            f"host={rec.get('ext_agent_host_id')} plan_usage={rec.get('plan_usage')} "
            f"scopes={' '.join(rec.get('scopes') or [])} access_token_valid_for={max(0, int(left))}s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="siwc_terra", description=__doc__.split("\n", 1)[0])
    ap.add_argument("--auth-file", type=Path, default=DEFAULT_AUTH)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lg = sub.add_parser("login", help="Sign in with ChatGPT (prints the authorize URL)")
    lg.add_argument("--port", type=int, default=0, help="loopback port (0 = any free port)")
    lg.add_argument("--timeout", type=float, default=180.0)
    lg.add_argument("--open", action="store_true", help="also open the URL in the default browser")
    lg.add_argument("--new", action="store_true", help="register a new client (ignore the saved issued client id)")
    lg.add_argument("--reconsent", action="store_true", help="ask for consent again (re-enable plan usage)")
    sub.add_parser("status")
    sub.add_parser("refresh", help="rotate the access + refresh tokens now")
    for name in ("logout", "revoke"):
        sub.add_parser(name, help="revoke the refresh token and clear local tokens")
    pb = sub.add_parser("probe", help="1 tiny call per arm: model / service_tier acceptance + echoed tier")
    pb.add_argument("--effort", choices=EFFORTS, default="low")
    pb.add_argument("--full", action="store_true", help="also 1 planner + 1 grounding call per arm")
    pb.add_argument("--out", type=Path, default=OUT)
    rn = sub.add_parser("run", help="paired, randomized, HTTP/2-warmed SSE benchmark")
    rn.add_argument("--reps", type=int, default=1)
    rn.add_argument("--cap", type=float, default=0.25, help="hard API spend cap, USD")
    rn.add_argument("--effort", choices=EFFORTS, default="low")
    rn.add_argument("--ground-tasks", type=int, default=12)
    rn.add_argument("--no-planner", action="store_true")
    rn.add_argument("--no-ground", action="store_true")
    rn.add_argument("--no-schema", action="store_true", help="OpenAI planner without text.format json_schema")
    rn.add_argument("--arms", nargs="+", help="subset of: siwc-default siwc-priority platform-default "
                                              "platform-priority haiku")
    rn.add_argument("--warmups", type=int, default=1)
    rn.add_argument("--priority-mult", type=float, default=2.0)
    rn.add_argument("--seed", type=int, default=7)
    rn.add_argument("--out", type=Path, default=OUT)
    sm = sub.add_parser("summarize")
    sm.add_argument("files", nargs="*", type=Path)
    sm.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    store = AuthStore(a.auth_file)
    try:
        if a.cmd == "login":
            rec = login(store, port=a.port, timeout=a.timeout, open_browser=a.open, new=a.new, reconsent=a.reconsent)
            print("signed in: " + _status_line(rec))
            if not rec.get("plan_usage"):
                print(f"ChatGPT plan usage NOT granted ({PLAN_SCOPE} missing): run `login --reconsent` to enable it.")
            print(f"Manage usage: {USAGE_URL}")
        elif a.cmd == "status":
            print(_status_line(store.load()))
        elif a.cmd == "refresh":
            print("refreshed: " + _status_line(refresh(store, force=True)))
        elif a.cmd in ("logout", "revoke"):
            ok = logout(store)
            print("signed out" + ("" if ok else f" locally; remote revocation NOT confirmed — disconnect PopOff "
                                                f"in ChatGPT Settings ({USAGE_URL})"))
        elif a.cmd == "probe":
            from .corpus import load
            probe(store, a.out, a.effort, a.full, load(CORPUS) if a.full else None)
        elif a.cmd == "run":
            arms = None
            if a.arms:
                every = {x.id: x for x in make_arms()}
                arms = [every[x] for x in a.arms]
            path = run(store, a.out, reps=a.reps, cap=a.cap, effort=a.effort, n_ground=a.ground_tasks, seed=a.seed,
                       warmups=a.warmups, priority_mult=a.priority_mult, arms=arms, schema=not a.no_schema,
                       planner=not a.no_planner, ground=not a.no_ground)
            md = summarize(load_rows([path]))
            (a.out / f"summary-{path.stem.removeprefix('rows-')}.md").write_text(md + "\n")
            print(md)
        elif a.cmd == "summarize":
            files = a.files or sorted(a.out.glob("rows-*.jsonl"))
            md = summarize(load_rows(files))
            (a.out / "summary.md").write_text(md + "\n")
            print(md)
    except (SiwcError, ForbiddenTier) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
