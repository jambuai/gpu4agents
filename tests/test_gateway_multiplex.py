"""One gateway, many projects: route by the /<project> prefix in the path.

The multiplexing gateway replaces one process per project. Claude Code points
ANTHROPIC_BASE_URL at http://127.0.0.1:PORT/<project-slug>; the gateway strips
the slug, finds that project's adapter and upstream, and forwards the rest.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from gpu4agents.core.config import GatewayConfig
from gpu4agents.gateway import EndpointSource, GatewayServer, get_adapter
from gpu4agents.gateway.server import ProjectRouter, RouteResolution


def _free_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _Echo(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n) if n else b""
        payload = json.dumps({"seen_path": self.path, "tag": self.server.tag}).encode()  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _start_upstream(tag: str):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Echo)
    httpd.tag = tag  # type: ignore[attr-defined]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _src(url: str) -> EndpointSource:
    return EndpointSource(
        lambda: {"endpoint": url, "base_url": url + "/v1", "api_key": "K", "model": "m"}, ttl=0.0
    )


def test_router_503s_an_empty_or_unknown_project():
    router = ProjectRouter(resolve_dir=lambda s: None, build_route=lambda p: None)
    assert isinstance(router("/"), str)
    reason = router("/ghost/v1/messages")
    assert isinstance(reason, str) and "ghost" in reason


def test_router_resolves_a_known_project_and_strips_the_slug():
    adapter = get_adapter(GatewayConfig(adapter="none"))
    src = _src("http://x")
    router = ProjectRouter(
        resolve_dir=lambda s: Path("/projects/" + s) if s == "proj" else None,
        build_route=lambda pdir: (adapter, src),
    )
    res = router("/proj/v1/messages")
    assert isinstance(res, RouteResolution)
    assert res.adapter is adapter and res.source is src
    assert res.upstream_path == "/v1/messages"  # slug stripped


def test_gateway_multiplexes_two_projects_by_path_prefix():
    upA, urlA = _start_upstream("A")
    upB, urlB = _start_upstream("B")
    routes = {
        "projA": (get_adapter(GatewayConfig(adapter="none")), _src(urlA)),
        "projB": (get_adapter(GatewayConfig(adapter="none")), _src(urlB)),
    }
    router = ProjectRouter(
        resolve_dir=lambda s: Path("/p/" + s) if s in routes else None,
        build_route=lambda pdir: routes[pdir.name],
    )
    cfg = GatewayConfig(listen=f"127.0.0.1:{_free_port()}")
    server = GatewayServer(cfg, resolver=router)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.2)
    base = f"http://{cfg.listen}"
    try:
        rA = httpx.post(f"{base}/projA/v1/messages", content=b"{}",
                        headers={"Content-Type": "application/json"}, timeout=10)
        assert rA.json()["tag"] == "A"
        assert rA.json()["seen_path"] == "/v1/messages"  # slug stripped before forwarding
        rB = httpx.post(f"{base}/projB/v1/messages", content=b"{}",
                        headers={"Content-Type": "application/json"}, timeout=10)
        assert rB.json()["tag"] == "B"
        r404 = httpx.post(f"{base}/nope/v1/messages", content=b"{}",
                          headers={"Content-Type": "application/json"}, timeout=10)
        assert r404.status_code == 503
        assert "nope" in r404.text
    finally:
        server.stop()
        upA.shutdown()
        upB.shutdown()


def test_gateway_503_body_is_valid_json_even_with_backticks():
    # Claude Code parses this body when an endpoint dies mid-run. A reason
    # with backticks (and no single quote) must not come out as repr-style
    # single-quoted, invalid JSON.
    msg = "no endpoint; run `gpu setup` first"
    cfg = GatewayConfig(listen=f"127.0.0.1:{_free_port()}")
    server = GatewayServer(cfg, resolver=lambda path: msg)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.2)
    try:
        r = httpx.get(f"http://{cfg.listen}/ep-x/v1/models", timeout=10)
        assert r.status_code == 503
        body = json.loads(r.text)  # must not raise
        assert body["error"]["type"] == "gateway_error"
        assert body["error"]["message"] == msg
    finally:
        server.stop()
