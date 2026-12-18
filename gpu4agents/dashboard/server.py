"""The dashboard's loopback HTTP server.

A stdlib ``ThreadingHTTPServer`` that serves a JSON API (``/api/state``) and a
self-contained HTML page (``/``). Control is on by default
(``dashboard.control_enabled``, true unless set to false); while on it also
accepts ``POST /api/control/<action>``
(each needs ``confirm: true`` in the body and a project the host manages) and
runs the injected action. It never loads a provider credential itself; it
assembles its state from an injected provider plus the reachability watch, and
the injected actions are what reach a provider. The token gate guards every
route when a token is set.
"""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlsplit

from ..core.config import DashboardConfig
from .auth import TokenGate
from .probe import ReachabilityWatch

_LOOPBACK = {"127.0.0.1", "localhost", "::1", ""}
# The self-contained page, read once at import; no external resources.
_PAGE = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")


def guard_bind(host: str, token: Optional[str], *, required: bool) -> None:
    """Refuse to serve the fleet open: a non-loopback bind needs a token.

    Raises ValueError when ``host`` is not loopback, ``required`` is set, and no
    token is configured. Loopback binds and token-protected binds are allowed.
    """
    if required and host not in _LOOPBACK and token is None:
        raise ValueError(
            f"refusing to bind {host!r} without a token: it would serve the fleet "
            "open to the network. Bind 127.0.0.1 and reach it over Tailscale/SSH, "
            "or set dashboard.options.token."
        )


def build_state(provider: Callable[[], dict], watch: ReachabilityWatch, now: float) -> dict[str, Any]:
    """Merge the provider's rows with the reachability watch into the API shape."""
    base = provider() or {}
    projects = list(base.get("projects") or [])
    instances = list(base.get("instances") or [])
    proxies = list(base.get("proxies") or [])
    probes: dict[str, Any] = {}
    for row in projects + instances + proxies:
        endpoint = row.get("endpoint") if isinstance(row, dict) else None
        if endpoint:
            snap = watch.snapshot(endpoint)
            probes[endpoint] = snap
            if isinstance(row, dict):
                row["reachable"] = snap.get("last_ok")
    return {
        "instances": instances,
        "projects": projects,
        "proxies": proxies,
        "probes": probes,
        "generated_at": now,
    }


_CONTROL_PREFIX = "/api/control/"
_ACCOUNT_PREFIX = "/api/account/"


def make_handler(provider, watch, gate: TokenGate, log: Callable[[str], None],
                 control_enabled: bool = False, actions: Optional[dict] = None,
                 project_dirs: Optional[dict] = None,
                 logs_fn: Optional[Callable[[str], str]] = None,
                 offers_fn: Optional[Callable[..., list]] = None,
                 providers_fn: Optional[Callable[..., list]] = None,
                 account_actions: Optional[dict] = None,
                 project_controllable: Optional[Callable[[str], bool]] = None,
                 ) -> type[BaseHTTPRequestHandler]:
    actions = actions or {}
    account_actions = account_actions or {}
    # Default: every known project is controllable (back-compat). When a
    # predicate is given, it decides per project from that project's own flag.
    _controllable = project_controllable or (lambda _name: True)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "gpu4agents-dashboard"

        def log_message(self, *_args):  # silence default stderr spam
            pass

        def _headers_dict(self) -> dict:
            return {k: v for k, v in self.headers.items()}

        def _send(self, code: int, body: bytes, ctype: str, extra: Optional[list] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for name, value in extra or []:
                self.send_header(name, value)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _unauthorized(self) -> None:
            self._send(401, b'{"error":"unauthorized"}', "application/json")

        def do_HEAD(self) -> None:  # cheap liveness probe
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            path, query = parts.path, parts.query
            if not gate.check(self._headers_dict(), query):
                return self._unauthorized()
            # a fresh ?token= hand-off sets the cookie so a phone stays logged in
            extra = []
            token = TokenGate._from_query(query)
            if token is not None and gate.token is not None:
                extra.append(("Set-Cookie", gate.cookie_header(token)))
            if path == "/api/state":
                state = build_state(provider, watch, time.time())
                state["control"] = control_enabled
                state["controllable"] = (
                    [n for n in project_dirs if _controllable(n)] if project_dirs else []
                )
                log(f"GET /api/state -> 200 ({len(state.get('projects', []))} projects)")
                return self._send(200, json.dumps(state).encode(), "application/json", extra)
            if path == "/api/logs":
                if logs_fn is None:
                    return self._send(404, b'{"error":"logs unavailable"}', "application/json")
                project = parse_qs(query).get("project", [None])[0]
                try:
                    text = logs_fn(project)
                except Exception as exc:  # noqa: BLE001
                    text = f"(logs error: {exc})"
                return self._send(200, (text or "").encode(), "text/plain; charset=utf-8", extra)
            if path == "/api/offers":
                if offers_fn is None:
                    return self._send(404, b'{"error":"offers unavailable"}', "application/json")
                project = parse_qs(query).get("project", [None])[0]
                try:
                    data = json.dumps({"offers": offers_fn(project), "project": project}).encode()
                except Exception as exc:  # noqa: BLE001
                    data = json.dumps({"error": str(exc)}).encode()
                return self._send(200, data, "application/json", extra)
            if path == "/api/providers":
                if providers_fn is None:
                    return self._send(404, b'{"error":"providers unavailable"}', "application/json")
                project = parse_qs(query).get("project", [None])[0]
                try:
                    data = json.dumps({"providers": providers_fn(project)}).encode()
                except Exception as exc:  # noqa: BLE001
                    data = json.dumps({"error": str(exc)}).encode()
                return self._send(200, data, "application/json", extra)
            if path == "/":
                return self._send(200, _PAGE.encode(), "text/html; charset=utf-8", extra)
            self._send(404, b'{"error":"not found"}', "application/json")

        def _read_json_body(self) -> Any:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            return json.loads(raw or b"{}")

        def do_POST(self) -> None:
            parts = urlsplit(self.path)
            path, query = parts.path, parts.query
            # Mutating routes exist only when control is enabled; otherwise 404.
            if not control_enabled:
                return self._send(404, b'{"error":"not found"}', "application/json")
            if path.startswith(_ACCOUNT_PREFIX):
                return self._handle_account(path, query)
            if not path.startswith(_CONTROL_PREFIX):
                return self._send(404, b'{"error":"not found"}', "application/json")
            if not gate.check(self._headers_dict(), query):
                return self._unauthorized()
            action = path[len(_CONTROL_PREFIX):]
            if action not in actions:
                return self._send(404, b'{"error":"unknown action"}', "application/json")
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                return self._send(400, b'{"error":"bad json"}', "application/json")
            if not (isinstance(body, dict) and body.get("confirm") is True):
                return self._send(400, b'{"error":"confirm required"}', "application/json")
            project = body.get("project")
            # The action targets the named project's own directory; refuse a
            # project this host does not know, so a card can only act on a real,
            # resolvable target (never a mistyped or foreign one).
            if project_dirs is not None and project not in project_dirs:
                payload = json.dumps({
                    "error": f"unknown project {project!r}; not one this host manages"
                }).encode()
                return self._send(409, payload, "application/json")
            # A project that set dashboard.control_enabled: false in its own
            # gpu.yaml is read-only, even from a control-enabled dashboard
            # started elsewhere. Refuse before running anything.
            if not _controllable(project):
                payload = json.dumps({
                    "error": f"project {project!r} is read-only "
                             "(its gpu.yaml sets dashboard.control_enabled: false)"
                }).encode()
                return self._send(403, payload, "application/json")
            log(f"POST /api/control/{action} project={project!r} -> running")
            try:
                result = actions[action](body)
            except Exception as exc:  # noqa: BLE001 - surface the action's failure as 500
                payload = json.dumps({"error": str(exc)}).encode()
                return self._send(500, payload, "application/json")
            payload = json.dumps({"ok": True, "action": action, "project": project, "result": result}).encode()
            self._send(200, payload, "application/json")

        def _handle_account(self, path: str, query: str) -> None:
            # Account-wide actions (today: connecting a provider): no project,
            # since ~/.gpu/credentials is one account for the whole host, not
            # per-project. Gated the same as a control action (token + confirm).
            if not gate.check(self._headers_dict(), query):
                return self._unauthorized()
            action = path[len(_ACCOUNT_PREFIX):]
            if action not in account_actions:
                return self._send(404, b'{"error":"unknown action"}', "application/json")
            try:
                body = self._read_json_body()
            except ValueError:
                return self._send(400, b'{"error":"bad json"}', "application/json")
            if not (isinstance(body, dict) and body.get("confirm") is True):
                return self._send(400, b'{"error":"confirm required"}', "application/json")
            log(f"POST /api/account/{action} -> running")  # never logs the body: it may hold a key
            try:
                result = account_actions[action](body)
            except Exception as exc:  # noqa: BLE001 - surface the action's failure as 500
                payload = json.dumps({"error": str(exc)}).encode()
                return self._send(500, payload, "application/json")
            payload = json.dumps({"ok": True, "action": action, "result": result}).encode()
            self._send(200, payload, "application/json")

    return Handler


class DashboardServer:
    def __init__(self, config: DashboardConfig, provider: Callable[[], dict],
                 watch: ReachabilityWatch, gate: TokenGate,
                 log: Callable[[str], None] = lambda _m: None,
                 actions: Optional[dict] = None, project_dirs: Optional[dict] = None,
                 logs_fn: Optional[Callable[[str], str]] = None,
                 offers_fn: Optional[Callable[..., list]] = None,
                 providers_fn: Optional[Callable[..., list]] = None,
                 account_actions: Optional[dict] = None,
                 project_controllable: Optional[Callable[[str], bool]] = None) -> None:
        host, port = config.listen_host_port
        guard_bind(host, gate.token, required=config.token_required_off_loopback)
        self._log = log
        handler = make_handler(provider, watch, gate, log,
                               control_enabled=config.control_enabled, actions=actions,
                               project_dirs=project_dirs, logs_fn=logs_fn, offers_fn=offers_fn,
                               providers_fn=providers_fn, account_actions=account_actions,
                               project_controllable=project_controllable)
        self._httpd = ThreadingHTTPServer((host, port), handler)
        self._httpd.daemon_threads = True
        self.host, self.port = host, port

    def serve_forever(self) -> None:
        self._log(f"dashboard listening on http://{self.host}:{self.port}")
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self._httpd.server_close()

    def stop(self) -> None:
        self._httpd.shutdown()
