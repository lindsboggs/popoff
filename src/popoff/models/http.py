"""Pooled, pre-warmed HTTP/2 transport with TTFB timing and secret-safe errors.

``ttfb_ms`` = request sent -> response headers received; ``total_ms`` = request sent -> body fully read.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import httpx

from .creds import redact


class ProviderError(RuntimeError):
    """``billed``: the provider answered 200 (the call costs money) but the reply was unusable; ``usage`` is set
    when its token counts could still be read. Budgets must charge these, not treat them as free."""

    def __init__(self, msg: str, status: int | None = None, usage: Any = None, billed: bool = False,
                 kind: str = "") -> None:
        super().__init__(redact(msg))
        self.status = status
        self.usage = usage
        self.billed = billed
        # "timeout" (connect / time-to-first-byte / stalled stream), "transport" (connection dropped), "http"
        # (non-2xx), "" (reply unusable). Callers retry stalls and transient transport/5xx failures once.
        self.kind = kind

    @property
    def retryable(self) -> bool:
        return self.kind in ("timeout", "transport") or (self.kind == "http" and self.status in (500, 502, 503, 504,
                                                                                                    529))


TimeoutArg = float | httpx.Timeout | None


def stall_timeout(stall_s: float, *, connect_s: float = 3.0) -> httpx.Timeout:
    """Per-request bound: connect, then at most ``stall_s`` without a single byte (time-to-first-byte, and any gap
    inside a streamed reply: SSE servers send pings, so a silent gap that long is a stall)."""
    return httpx.Timeout(connect=connect_s, read=stall_s, write=max(5.0, stall_s), pool=2.0)


def _timeout_error(url: str, e: httpx.TimeoutException) -> ProviderError:
    # a read / write timeout means the request was already sent: it may still be processed and billed
    sent = isinstance(e, (httpx.ReadTimeout, httpx.WriteTimeout))
    return ProviderError(f"{urlsplit(url).netloc}: {type(e).__name__} (stalled, no reply)", billed=sent,
                         kind="timeout")


def post_json_bounded(t: Any, url: str, headers: dict[str, str], payload: dict[str, Any],
                      timeout: TimeoutArg) -> tuple[dict[str, Any], float, float]:
    """``t.post_json`` with a per-request timeout when the transport supports one (test fakes may not)."""
    if timeout is not None and _accepts_timeout(t.post_json):
        return t.post_json(url, headers, payload, timeout=timeout)
    return t.post_json(url, headers, payload)


def _accepts_timeout(fn: Callable[..., Any]) -> bool:
    import inspect
    try:
        return "timeout" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _host_key(url_or_host: str) -> str:
    if "://" in url_or_host:
        return urlsplit(url_or_host).netloc.lower()
    return url_or_host.strip().lower()


class Transport:
    """Thread-safe pooled HTTP/2 transport.

    ``httpcore``'s sync ``HTTP2Connection`` uses separate read/write locks on a shared TLS socket, which
    raises ``Errno 11`` / kills paired streams if two threads share one ``httpx.Client(http2=True)``
    simultaneously. We therefore lease exclusive ``httpx.Client`` instances from a bounded LIFO pool:
    steady-state sequential calls always reuse the warmest single client (full HTTP/2 keepalive), while
    overlapping calls from concurrent threads each run on an isolated client/socket with zero races.
    """

    def __init__(self, timeout: float = 20.0, *, max_clients: int = 8,
                 client_factory: Callable[[], httpx.Client] | None = None) -> None:
        self._timeout = timeout
        self._max_clients = max(1, int(max_clients))
        self._client_factory = client_factory or self._new_client
        self._pool_lock = threading.Lock()
        self._closed = False
        self.client = self._client_factory()
        self._idle: list[httpx.Client] = [self.client]
        self.last_activity_t: float = 0.0
        self._host_activity: dict[str, float] = {}
        self._act_lock = threading.Lock()

    def _new_client(self) -> httpx.Client:
        return httpx.Client(
            http2=True, timeout=self._timeout, follow_redirects=False,
            limits=httpx.Limits(max_keepalive_connections=8, keepalive_expiry=120),
        )

    def _acquire_client(self) -> httpx.Client:
        with self._pool_lock:
            if self._closed:
                raise ProviderError("HTTP transport is closed")
            if self._idle:
                return self._idle.pop()
        return self._client_factory()

    def _release_client(self, c: httpx.Client, *, healthy: bool = True) -> None:
        close_it = False
        with self._pool_lock:
            if self._closed or not healthy or len(self._idle) >= self._max_clients:
                close_it = True
            else:
                self._idle.append(c)
        if close_it:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass

    def _mark_activity(self, url: str) -> float:
        now = time.monotonic()
        host = _host_key(url)
        with self._act_lock:
            self.last_activity_t = now
            if host:
                self._host_activity[host] = now
        return now

    def host_activity(self, url_or_host: str) -> float:
        """Last monotonic activity timestamp for ``url_or_host``'s host (0.0 if never touched)."""
        host = _host_key(url_or_host)
        with self._act_lock:
            return self._host_activity.get(host, 0.0)

    def is_host_stale(self, url_or_host: str, idle_s: float) -> bool:
        """True when ``url_or_host`` has not had traffic within ``idle_s`` seconds."""
        last_t = self.host_activity(url_or_host)
        return not last_t or (time.monotonic() - last_t) >= idle_s

    def warm(self, url: str, headers: dict[str, str]) -> float:
        """Open the TLS/HTTP2 connection to ``url``'s host ahead of the first timed call."""
        u = urlsplit(url)
        t = time.perf_counter()
        c = self._acquire_client()
        healthy = True
        try:
            c.get(f"{u.scheme}://{u.netloc}/", headers=headers)
            self._mark_activity(url)
        except httpx.HTTPError:
            healthy = False
        finally:
            self._release_client(c, healthy=healthy)
        return (time.perf_counter() - t) * 1000

    def warm_if_stale(self, url: str, headers: dict[str, str], idle_s: float) -> float | None:
        """Warm ``url``'s host only if that specific host has been idle for >= ``idle_s`` seconds."""
        if not self.is_host_stale(url, idle_s):
            return None
        return self.warm(url, headers)

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any],
                  timeout: TimeoutArg = None) -> tuple[dict[str, Any], float, float]:
        body = json.dumps(payload).encode()
        t0 = time.perf_counter()
        c = self._acquire_client()
        healthy = True
        extra: dict[str, Any] = {"timeout": timeout} if timeout is not None else {}
        try:
            with c.stream("POST", url, headers={**headers, "content-type": "application/json"},
                          content=body, **extra) as r:
                t1 = time.perf_counter()
                raw = r.read()
                t2 = time.perf_counter()
                status = r.status_code
                self._mark_activity(url)
        except httpx.TimeoutException as e:
            healthy = False
            raise _timeout_error(url, e) from None
        except httpx.HTTPError as e:
            healthy = False
            raise ProviderError(f"{urlsplit(url).netloc}: {type(e).__name__}: {e}", kind="transport") from None
        finally:
            self._release_client(c, healthy=healthy)
        if status >= 300:
            detail = raw.decode(errors="replace")[:400]
            raise ProviderError(f"HTTP {status} from {urlsplit(url).netloc}: {detail}", status, kind="http")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            raise ProviderError(f"non-JSON reply from {urlsplit(url).netloc}: {raw[:200]!r}") from None
        return data, (t1 - t0) * 1000, (t2 - t0) * 1000

    def post_sse(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        timeout: TimeoutArg = None,
    ) -> tuple[list[tuple[str, dict[str, Any]]], float, float]:
        """POST JSON and consume a ``text/event-stream`` SSE response incrementally.

        Invokes ``on_event(event_name, parsed_json)`` as each SSE event arrives, returning
        ``(events, ttfb_ms, total_ms)``. Updates per-host HTTP/2 activity tracking.
        """
        body = json.dumps(payload).encode()
        req_headers = {**headers, "content-type": "application/json", "accept": "text/event-stream"}
        t0 = time.perf_counter()
        events: list[tuple[str, dict[str, Any]]] = []
        c = self._acquire_client()
        healthy = True
        extra: dict[str, Any] = {"timeout": timeout} if timeout is not None else {}
        try:
            with c.stream("POST", url, headers=req_headers, content=body, **extra) as r:
                t1 = time.perf_counter()
                status = r.status_code
                if status >= 300:
                    raw = r.read()
                    self._mark_activity(url)
                    detail = raw.decode(errors="replace")[:400]
                    raise ProviderError(f"HTTP {status} from {urlsplit(url).netloc}: {detail}", status, kind="http")
                ev_name = ""
                data_lines: list[str] = []

                def _flush() -> None:
                    nonlocal ev_name
                    if not data_lines:
                        ev_name = ""
                        return
                    joined = "\n".join(data_lines).strip()
                    data_lines.clear()
                    cur_ev = ev_name
                    ev_name = ""
                    if not joined or joined == "[DONE]":
                        return
                    try:
                        obj = json.loads(joined)
                    except json.JSONDecodeError:
                        return
                    if not isinstance(obj, dict):
                        return
                    name = cur_ev or str(obj.get("type") or "")
                    events.append((name, obj))
                    if on_event is not None:
                        on_event(name, obj)

                for line in r.iter_lines():
                    if not line:
                        _flush()
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        ev_name = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip(" "))
                _flush()
                t2 = time.perf_counter()
                self._mark_activity(url)
        except ProviderError:
            raise
        except httpx.TimeoutException as e:
            healthy = False
            raise _timeout_error(url, e) from None
        except httpx.HTTPError as e:
            healthy = False
            raise ProviderError(f"{urlsplit(url).netloc}: {type(e).__name__}: {e}", kind="transport") from None
        finally:
            self._release_client(c, healthy=healthy)
        return events, (t1 - t0) * 1000, (t2 - t0) * 1000

    def close(self) -> None:
        with self._pool_lock:
            self._closed = True
            clients = list(self._idle)
            self._idle.clear()
        for c in clients:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
