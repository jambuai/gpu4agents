"""The loopback HTTP server behind ``gpu gateway``.

A stdlib ``ThreadingHTTPServer`` bound to 127.0.0.1 that forwards every request
to the rented machine's current endpoint, applying the selected adapter first.
It re-reads the endpoint from state (via an injected provider) so it keeps
working when the machine is re-rented at a new host:port, and refreshes on a
connection error. Responses stream straight through (chunked), so SSE and large
bodies are untouched.

httpx is the only non-stdlib dependency, and it is already required by the CLI.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional

import httpx

from ..core.config import GatewayConfig
from .base import GatewayAdapter, Upstream

# Hop-by-hop headers (RFC 7230) plus ones we always recompute. Never forwarded.
HOP = {
    "connection", "keep-alive", "transfer-encoding", "upgrade", "proxy-connection",
    "te", "trailer", "host", "content-length", "accept-encoding",
}


class EndpointSource:
    """Caches the current upstream; refreshes after ``ttl`` or when forced."""

    def __init__(self, provider: Callable[[], dict], ttl: float = 60.0) -> None:
        self._provider = provider
        self._ttl = ttl
        self._lock = threading.Lock()
        self._at = 0.0
        self._up: Optional[Upstream] = None

    def get(self, force: bool = False) -> Optional[Upstream]:
        with self._lock:
            if not force and self._up and (time.time() - self._at) < self._ttl:
                return self._up
            try:
                conn = self._provider()
            except Exception:  # noqa: BLE001 - never let a state read kill the server
                conn = None
            self._at = time.time()
            self._up = Upstream.from_connection(conn) if conn and conn.get("endpoint") else None
            return self._up


class RouteResolution:
    """Where one request goes: which adapter and upstream, and the path to send
    upstream (with any ``/<project>`` prefix already stripped)."""

    __slots__ = ("adapter", "source", "upstream_path")

    def __init__(self, adapter: GatewayAdapter, source: EndpointSource, upstream_path: str) -> None:
        self.adapter = adapter
        self.source = source
        self.upstream_path = upstream_path


# A resolver maps a request path to a RouteResolution, or returns a string that
# is the reason for a 503 (unknown project, project not ready).
Resolver = Callable[[str], "RouteResolution | str"]


def single_route(adapter: GatewayAdapter, source: EndpointSource) -> Resolver:
    """One fixed adapter+upstream for every path (the classic one-project gateway)."""

    def resolve(path: str) -> "RouteResolution | str":
        return RouteResolution(adapter, source, path)

    return resolve


class ProjectRouter:
    """Routes ``/<project-slug>/rest`` to that project's adapter and upstream.

    ``resolve_dir(slug)`` returns the project directory for a slug (or None), and
    ``build_route(project_dir)`` returns ``(adapter, EndpointSource)`` for it (or
    None when the project has no gpu.yaml the gateway can serve). Built routes are
    cached per slug; the EndpointSource still refreshes the upstream per its TTL,
    so a re-rented machine is followed without rebuilding the route.
    """

    def __init__(self, resolve_dir: Callable[[str], Optional["Path"]],
                 build_route: Callable[["Path"], Optional[tuple]],
                 log: Callable[[str], None] = lambda _m: None) -> None:
        self._resolve_dir = resolve_dir
        self._build_route = build_route
        self._log = log
        self._lock = threading.Lock()
        self._cache: dict[str, tuple] = {}

    def __call__(self, path: str) -> "RouteResolution | str":
        slug, _, rest = path.lstrip("/").partition("/")
        if not slug:
            return "no project in the path: point ANTHROPIC_BASE_URL at http://HOST:PORT/<project>"
        with self._lock:
            route = self._cache.get(slug)
            if route is None:
                project_dir = self._resolve_dir(slug)
                if project_dir is None:
                    return f"unknown project '{slug}': not registered here (run `gpu setup` in it)"
                route = self._build_route(project_dir)
                if route is None:
                    return f"project '{slug}' is not ready: run `gpu setup`"
                self._cache[slug] = route
                self._log(f"routing /{slug} -> {project_dir}")
        adapter, source = route
        return RouteResolution(adapter, source, "/" + rest)


def make_handler(resolver: Resolver, log: Callable[[str], None],
                 kind: str = "single") -> type[BaseHTTPRequestHandler]:

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "gpu4agents-gateway"

        def log_message(self, *_args):  # silence the default stderr spam
            pass

        def _identify(self) -> None:
            # So `gpu claude` can tell a >=0.22 multiplexer from a legacy
            # single-project daemon before it trusts the port.
            self.send_header("X-Gpu4agents-Gateway", kind)

        def _error(self, code: int, message: str) -> None:
            # json.dumps, not an f-string with {message!r}: repr emits
            # single-quoted strings, which are not valid JSON. The client
            # (Claude Code) parses this body when an endpoint dies mid-run.
            body = json.dumps({"error": {"type": "gateway_error", "message": message}}).encode()
            self.send_response(code)
            self._identify()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _proxy(self) -> None:
            resolution = resolver(self.path)
            if isinstance(resolution, str):
                return self._error(503, resolution)
            adapter = resolution.adapter
            source = resolution.source
            upstream_path = resolution.upstream_path
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            last_err: Optional[Exception] = None
            for attempt in range(2):
                up = source.get(force=attempt > 0)
                if up is None:
                    return self._error(503, "no endpoint; run `gpu setup` first")
                headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
                headers, out = adapter.rewrite_request(headers, body, up)
                url = up.endpoint.rstrip("/") + adapter.target_path(upstream_path)
                try:
                    with httpx.Client(timeout=httpx.Timeout(600.0, connect=15.0)) as client:
                        with client.stream(self.command, url, content=out, headers=headers) as resp:
                            status, out_headers, chunks = adapter.translate_response(
                                out, resp.status_code, dict(resp.headers), resp.iter_raw(65536)
                            )
                            log(f"{self.command} {self.path} -> {resp.status_code}")
                            self.send_response(status)
                            self._identify()
                            for k, v in out_headers.items():
                                if k.lower() not in HOP:
                                    self.send_header(k, v)
                            self.send_header("Transfer-Encoding", "chunked")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            for chunk in chunks:
                                if chunk:
                                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                                    self.wfile.flush()
                            self.wfile.write(b"0\r\n\r\n")
                    self.close_connection = True
                    return
                except httpx.ConnectError as exc:
                    last_err = exc
                    log(f"{self.command} {self.path} -> connect error; refreshing endpoint")
                    continue
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                    return
            self._error(503, f"upstream unreachable ({last_err}); it may have stopped when idle")

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _proxy

        def do_HEAD(self) -> None:  # cheap liveness + identity probe
            self.send_response(200)
            self._identify()
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

    return Handler


class GatewayServer:
    """Owns the ThreadingHTTPServer; ``serve_forever`` blocks."""

    def __init__(self, config: GatewayConfig, adapter: Optional[GatewayAdapter] = None,
                 source: Optional[EndpointSource] = None,
                 log: Callable[[str], None] = lambda _m: None, *,
                 resolver: Optional[Resolver] = None) -> None:
        host, port = config.listen_host_port
        self._log = log
        if resolver is None:
            if adapter is None or source is None:
                raise ValueError("GatewayServer needs either (adapter, source) or resolver=")
            resolver = single_route(adapter, source)
            self._adapter_name = adapter.name
            kind = "single"
        else:
            self._adapter_name = "multiplex"
            kind = "multiplex"
        handler = make_handler(resolver, log, kind)
        self._httpd = ThreadingHTTPServer((host, port), handler)
        self._httpd.daemon_threads = True
        self.host, self.port = host, port

    def serve_forever(self) -> None:
        self._log(f"gateway listening on http://{self.host}:{self.port} (adapter={self._adapter_name})")
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self._httpd.server_close()

    def stop(self) -> None:
        """Ask ``serve_forever`` to return (safe to call from another thread)."""
        self._httpd.shutdown()
