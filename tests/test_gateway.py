from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from gpu4agents.core.config import GatewayConfig, RuntimeConfig
from gpu4agents.gateway import EndpointSource, GatewayServer, ProjectRouter, adapter_names, get_adapter
from gpu4agents.gateway.base import Upstream
from gpu4agents.gateway import service as svc

from conftest import BASE_CONFIG

UP = Upstream("http://1.2.3.4:40301", "http://1.2.3.4:40301/v1", "SECRETKEY", "served/Model-27B")


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# --- adapters --------------------------------------------------------------

def test_builtin_adapters_registered():
    assert adapter_names() == ["anthropic", "anthropic-openai", "none", "openai"]


def test_anthropic_drops_client_creds_and_injects_key():
    cfg = GatewayConfig(adapter="anthropic")
    adapter = get_adapter(cfg)
    headers = {"Authorization": "Bearer OAUTH-LEAK", "x-api-key": "leak",
               "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
    out_h, _ = adapter.rewrite_request(dict(headers), b"", UP)
    assert out_h["Authorization"] == "Bearer SECRETKEY"
    assert out_h["x-api-key"] == "SECRETKEY"
    assert "OAUTH-LEAK" not in json.dumps(out_h)
    assert out_h["anthropic-version"] == "2023-06-01"  # harmless header preserved


def test_model_rewrite_and_effort_normalization():
    cfg = GatewayConfig(
        adapter="anthropic",
        reasoning_effort={"map": {"high": "xhigh"}, "supported": ["xhigh", "medium", "low"],
                          "on_unsupported": "drop"},
    )
    adapter = get_adapter(cfg)
    body = json.dumps({"model": "claude-opus-4-8", "reasoning_effort": "high",
                       "reasoning": {"effort": "high"}}).encode()
    _, out = adapter.rewrite_request({"Content-Type": "application/json"}, body, UP)
    obj = json.loads(out)
    assert obj["model"] == "served/Model-27B"
    assert obj["reasoning_effort"] == "xhigh"
    assert obj["reasoning"]["effort"] == "xhigh"


def test_effort_in_output_config_is_normalized():
    # Claude Code sends the effort as output_config.effort, not reasoning_effort.
    cfg = GatewayConfig(adapter="anthropic",
                        reasoning_effort={"map": {"high": "xhigh"}, "supported": ["xhigh", "medium", "low"],
                                          "on_unsupported": "drop"})
    adapter = get_adapter(cfg)
    body = json.dumps({"output_config": {"effort": "high"},
                       "thinking": {"type": "adaptive"}}).encode()
    _, out = adapter.rewrite_request({"Content-Type": "application/json"}, body, UP)
    assert json.loads(out)["output_config"]["effort"] == "xhigh"


def test_effort_unsupported_is_dropped():
    cfg = GatewayConfig(adapter="openai",
                        reasoning_effort={"supported": ["xhigh", "medium", "low"], "on_unsupported": "drop"})
    adapter = get_adapter(cfg)
    _, out = adapter.rewrite_request({"Content-Type": "application/json"},
                                     json.dumps({"reasoning_effort": "ultra"}).encode(), UP)
    assert "reasoning_effort" not in json.loads(out)


def test_effort_default_is_noop_keeps_standard_high():
    # default policy must not break a standard OpenAI server that accepts "high"
    adapter = get_adapter(GatewayConfig(adapter="openai"))
    _, out = adapter.rewrite_request({"Content-Type": "application/json"},
                                     json.dumps({"reasoning_effort": "high"}).encode(), UP)
    assert json.loads(out)["reasoning_effort"] == "high"


def test_effort_error_policy_raises():
    cfg = GatewayConfig(adapter="openai",
                        reasoning_effort={"supported": ["low"], "on_unsupported": "error"})
    adapter = get_adapter(cfg)
    with pytest.raises(ValueError):
        adapter.rewrite_request({"Content-Type": "application/json"},
                                json.dumps({"reasoning_effort": "high"}).encode(), UP)


def test_none_adapter_is_passthrough():
    adapter = get_adapter(GatewayConfig(adapter="none"))
    h, b = adapter.rewrite_request({"Authorization": "Bearer keep"}, b"x", UP)
    assert h == {"Authorization": "Bearer keep"} and b == b"x"


def test_unknown_adapter_errors():
    from gpu4agents.core.errors import JambuError
    with pytest.raises(JambuError):
        get_adapter(GatewayConfig(adapter="nope"))


# --- config ----------------------------------------------------------------

def test_config_defaults_gateway_off():
    rc = RuntimeConfig.model_validate(BASE_CONFIG)
    assert rc.gateway.enabled is False
    assert rc.gateway.adapter == "openai"


def test_config_parses_gateway_section():
    body = dict(BASE_CONFIG)
    body["gateway"] = {"enabled": True, "adapter": "anthropic", "listen": "127.0.0.1:18080"}
    rc = RuntimeConfig.model_validate(body)
    assert rc.gateway.listen_host_port == ("127.0.0.1", 18080)


def test_bad_listen_rejected():
    with pytest.raises(ValueError):
        GatewayConfig(listen="not-a-port").listen_host_port


# --- service (one per-user systemd unit) -----------------------------------

def test_service_unit_is_one_per_user_and_boot_safe():
    unit = svc.render_unit(python="/usr/bin/python3")
    assert "Type=simple" in unit
    assert "Restart=always" in unit
    assert "WantedBy=default.target" in unit
    assert "gpu4agents" in unit and "gateway" in unit
    assert svc.unit_name() == svc.PREFIX  # one unit, no per-project slug


def test_project_slug_is_stable_and_per_project(tmp_path):
    a = svc.project_slug(tmp_path / "proj-a")
    b = svc.project_slug(tmp_path / "proj-b")
    assert a != b
    assert a == svc.project_slug(tmp_path / "proj-a")  # deterministic


# --- Task 1: the daemon says what it is, so gpu claude won't trust a legacy one ---

def test_gateway_head_identifies_as_multiplex():
    cfg = GatewayConfig(listen=f"127.0.0.1:{_free_port()}")
    router = ProjectRouter(lambda slug: None, lambda d: None)
    server = GatewayServer(cfg, resolver=router)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.2)
    try:
        r = httpx.head(f"http://{cfg.listen}/", timeout=5)
        assert r.status_code == 200
        assert r.headers.get("X-Gpu4agents-Gateway") == "multiplex"
    finally:
        server.stop()


def test_single_route_server_identifies_as_single():
    cfg = GatewayConfig(adapter="none", listen=f"127.0.0.1:{_free_port()}")
    source = EndpointSource(
        lambda: {"endpoint": "http://127.0.0.1:9/", "base_url": "http://127.0.0.1:9/v1",
                 "api_key": "K", "model": "m"}, ttl=0.0)
    server = GatewayServer(cfg, get_adapter(cfg), source)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.2)
    try:
        r = httpx.head(f"http://{cfg.listen}/", timeout=5)
        assert r.status_code == 200
        assert r.headers.get("X-Gpu4agents-Gateway") == "single"
    finally:
        server.stop()


# --- daemon lifecycle: start records a pid, stop/status are user-level ------

def test_gateway_start_records_its_pid(monkeypatch):
    from typer.testing import CliRunner
    from gpu4agents.cli.main import app
    from gpu4agents.cli import gateway as gw

    recorded = {}

    class _Stub:
        def __init__(self, *a, **k):
            pass

        def serve_forever(self):
            pass

    monkeypatch.setattr(gw, "GatewayServer", _Stub)
    monkeypatch.setattr(gw.gw_process, "write_pidfile", lambda pid=None: recorded.update(wrote=True))
    r = CliRunner().invoke(app, ["gateway", "start"])
    assert r.exit_code == 0, r.stdout
    assert recorded.get("wrote") is True  # it recorded its pid for `gateway stop`


def test_gateway_stop_ends_the_daemon():
    import subprocess
    from typer.testing import CliRunner
    from gpu4agents.cli.main import app
    from gpu4agents.gateway import process as proc

    child = subprocess.Popen(["sleep", "30"])
    proc.write_pidfile(child.pid)
    try:
        r = CliRunner().invoke(app, ["--json", "gateway", "stop"])
        assert r.exit_code == 0, r.stdout
        payload = json.loads(r.stdout)
        assert payload["stopped"] is True
        assert payload["pid"] == child.pid
        child.wait(timeout=5)
        assert proc.read_pidfile() is None
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_gateway_status_reports_the_running_pid():
    import subprocess
    from typer.testing import CliRunner
    from gpu4agents.cli.main import app
    from gpu4agents.gateway import process as proc

    child = subprocess.Popen(["sleep", "30"])
    proc.write_pidfile(child.pid)
    try:
        r = CliRunner().invoke(app, ["--json", "gateway", "status"])
        assert r.exit_code == 0, r.stdout
        assert json.loads(r.stdout)["pid"] == child.pid
    finally:
        child.kill()
        child.wait()


# --- end to end: forward + rewrite + follow the endpoint -------------------

class _Echo(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        payload = json.dumps({
            "seen_path": self.path,
            "seen_auth": self.headers.get("Authorization"),
            "seen_body": body.decode(),
            "tag": self.server.tag,  # type: ignore[attr-defined]
        }).encode()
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


def test_gateway_forwards_rewrites_and_follows_endpoint():
    up1, url1 = _start_upstream("first")
    up2, url2 = _start_upstream("second")
    current = {"endpoint": url1, "api_key": "KEY1", "model": "real/Model"}

    cfg = GatewayConfig(adapter="anthropic", listen=f"127.0.0.1:{_free_port()}",
                        reasoning_effort={"map": {"high": "xhigh"}})
    source = EndpointSource(lambda: dict(current, base_url=current["endpoint"] + "/v1"), ttl=0.0)
    server = GatewayServer(cfg, get_adapter(cfg), source)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.2)
    base = f"http://{cfg.listen}"
    try:
        r = httpx.post(f"{base}/v1/messages",
                       headers={"Authorization": "Bearer OAUTH-LEAK", "Content-Type": "application/json"},
                       content=json.dumps({"model": "claude-x", "reasoning_effort": "high"}).encode(),
                       timeout=10)
        seen = r.json()
        assert seen["tag"] == "first"
        assert seen["seen_path"] == "/v1/messages"
        assert seen["seen_auth"] == "Bearer KEY1"           # injected instance key
        body = json.loads(seen["seen_body"])
        assert body["model"] == "real/Model"                # model rewritten
        assert body["reasoning_effort"] == "xhigh"          # effort normalized

        # re-rent: endpoint changes; ttl=0 means every request re-reads it
        current["endpoint"] = url2
        current["api_key"] = "KEY2"
        r2 = httpx.post(f"{base}/v1/messages",
                        headers={"Content-Type": "application/json"},
                        content=json.dumps({"model": "m"}).encode(), timeout=10)
        assert r2.json()["tag"] == "second"                 # gateway followed the machine
    finally:
        server.stop()
        up1.shutdown()
        up2.shutdown()


# --- Task 3: adapters can rewrite the path and translate the response -------

from gpu4agents.gateway.base import GatewayAdapter  # noqa: E402


class _PathAndBodyAdapter(GatewayAdapter):
    """Rewrites /a -> /b and prefixes the streamed response body."""

    name = "stub"

    def rewrite_request(self, headers, body, upstream):
        return headers, body

    def target_path(self, path):
        return "/b" if path == "/a" else path

    def translate_response(self, request_body, status, headers, chunks):
        def gen():
            yield b"TRANSLATED:"
            for c in chunks:
                yield c
        return status, {**headers, "Content-Type": "text/plain"}, gen()


def test_default_adapter_is_response_passthrough():
    # the built-in anthropic adapter must not touch the path or the body
    a = get_adapter(GatewayConfig(adapter="anthropic"))
    assert a.target_path("/v1/messages") == "/v1/messages"
    status, headers, chunks = a.translate_response(b"{}", 200, {"X": "y"}, iter([b"hello"]))
    assert status == 200 and headers == {"X": "y"} and b"".join(chunks) == b"hello"


def test_gateway_lets_adapter_rewrite_path_and_translate_body():
    up, url = _start_upstream("echo")
    current = {"endpoint": url, "api_key": "K", "model": "m"}
    cfg = GatewayConfig(adapter="none", listen=f"127.0.0.1:{_free_port()}")
    source = EndpointSource(lambda: dict(current, base_url=url + "/v1"), ttl=0.0)
    server = GatewayServer(cfg, _PathAndBodyAdapter(cfg), source)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.2)
    try:
        r = httpx.post(f"http://{cfg.listen}/a",
                       headers={"Content-Type": "application/json"},
                       content=b'{"x":1}', timeout=10)
        assert r.content.startswith(b"TRANSLATED:")   # response body was translated
        seen = json.loads(r.content[len(b"TRANSLATED:"):])
        assert seen["seen_path"] == "/b"              # path was rewritten /a -> /b
        assert seen["tag"] == "echo"
    finally:
        server.stop()
        up.shutdown()


# --- Task 6: end to end - serve Anthropic over a fake OpenAI backend --------

def _anthropic_events(raw: bytes):
    out = []
    for block in raw.split(b"\n\n"):
        block = block.strip()
        if not block:
            continue
        name = data = None
        for line in block.split(b"\n"):
            if line.startswith(b"event:"):
                name = line[6:].strip().decode()
            elif line.startswith(b"data:"):
                data = json.loads(line[5:].strip())
        out.append((name, data))
    return out


class _OpenAIChat(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        self.server.seen_path = self.path          # type: ignore[attr-defined]
        self.server.seen_body = body               # type: ignore[attr-defined]
        if body.get("stream"):
            sse = (
                b'data: {"id":"x","model":"m","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}\n\n'
                b'data: {"id":"x","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                b'data: {"id":"x","choices":[],"usage":{"prompt_tokens":4,"completion_tokens":1}}\n\n'
                b'data: [DONE]\n\n'
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)
        else:
            payload = json.dumps({
                "id": "chatcmpl-x", "model": "m",
                "choices": [{"message": {"role": "assistant", "content": "Hi there"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)


def _start_openai_chat():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _OpenAIChat)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _run_gateway(adapter_name):
    up, url = _start_openai_chat()
    cfg = GatewayConfig(adapter=adapter_name, listen=f"127.0.0.1:{_free_port()}")
    source = EndpointSource(lambda: {"endpoint": url, "base_url": url + "/v1",
                                     "api_key": "KEY", "model": "served/Model"}, ttl=0.0)
    server = GatewayServer(cfg, get_adapter(cfg), source)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.2)
    return up, server, cfg


def test_e2e_anthropic_over_openai_nonstreaming():
    up, server, cfg = _run_gateway("anthropic-openai")
    try:
        r = httpx.post(f"http://{cfg.listen}/v1/messages",
                       headers={"x-api-key": "LEAK", "Content-Type": "application/json"},
                       content=json.dumps({"model": "claude-x", "max_tokens": 16,
                                           "messages": [{"role": "user", "content": "hi"}]}).encode(),
                       timeout=10)
        msg = r.json()
        assert msg["type"] == "message"
        assert msg["content"] == [{"type": "text", "text": "Hi there"}]
        assert msg["usage"] == {"input_tokens": 4, "output_tokens": 2}
        # the backend saw an OpenAI chat request at the rewritten path
        assert up.seen_path == "/v1/chat/completions"
        assert up.seen_body["model"] == "served/Model"      # renamed
        assert up.seen_body["messages"][-1] == {"role": "user", "content": "hi"}
    finally:
        server.stop()
        up.shutdown()


def test_e2e_anthropic_over_openai_streaming():
    up, server, cfg = _run_gateway("anthropic-openai")
    try:
        with httpx.stream("POST", f"http://{cfg.listen}/v1/messages",
                          headers={"Content-Type": "application/json"},
                          content=json.dumps({"model": "claude-x", "max_tokens": 16, "stream": True,
                                              "messages": [{"role": "user", "content": "hi"}]}).encode(),
                          timeout=10) as resp:
            raw = b"".join(resp.iter_raw())
        events = _anthropic_events(raw)
        names = [n for n, _ in events]
        assert names[0] == "message_start" and names[-1] == "message_stop"
        text = "".join(d["delta"]["text"] for n, d in events
                        if n == "content_block_delta" and d["delta"]["type"] == "text_delta")
        assert text == "Hi"
        assert up.seen_body["stream"] is True
    finally:
        server.stop()
        up.shutdown()


def test_streaming_is_forwarded_as_it_arrives_not_when_it_ends():
    release = threading.Event()

    class _Slow(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n')
            self.wfile.flush()
            release.wait(5)
            self.wfile.write(b"data: [DONE]\n\n")

    up = ThreadingHTTPServer(("127.0.0.1", 0), _Slow)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{up.server_address[1]}"
    cfg = GatewayConfig(adapter="anthropic-openai", listen=f"127.0.0.1:{_free_port()}")
    source = EndpointSource(lambda: {"endpoint": url, "base_url": url + "/v1",
                                     "api_key": "K", "model": "m"}, ttl=0.0)
    server = GatewayServer(cfg, get_adapter(cfg), source)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.2)
    try:
        started = time.monotonic()
        with httpx.stream("POST", f"http://{cfg.listen}/v1/messages",
                          json={"model": "x", "max_tokens": 8, "stream": True, "messages": []},
                          timeout=10) as resp:
            seen = b""
            for chunk in resp.iter_raw():
                seen += chunk
                if b"first" in seen:
                    break
        assert b"first" in seen and time.monotonic() - started < 4
    finally:
        release.set()
        server.stop()
        up.shutdown()


# --- 0.24.0: gateway install/uninstall clean up legacy per-project units ----

def test_legacy_per_project_units_are_detected_but_not_the_current_unit(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    d = svc.unit_dir()
    d.mkdir(parents=True)
    legacy_a = d / f"{svc.PREFIX}-proj-a-1234abcd.service"
    legacy_b = d / f"{svc.PREFIX}-proj-b-5678efgh.service"
    current = d / f"{svc.PREFIX}.service"
    for p in (legacy_a, legacy_b, current):
        p.write_text("x")
    assert set(svc.legacy_unit_files()) == {legacy_a, legacy_b}  # the per-user unit is excluded


def test_remove_legacy_units_deletes_units_and_enable_symlinks(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    d = svc.unit_dir()
    d.mkdir(parents=True)
    legacy = d / f"{svc.PREFIX}-old-0000beef.service"
    legacy.write_text("x")
    current = d / f"{svc.PREFIX}.service"
    current.write_text("x")
    wants = d / "default.target.wants"
    wants.mkdir()
    (wants / legacy.name).symlink_to(legacy)

    removed = svc.remove_legacy_units()

    assert not legacy.exists()
    assert not (wants / legacy.name).exists()  # enable symlink gone too
    assert current.exists()                    # the per-user unit is untouched
    assert str(legacy) in removed and str(wants / legacy.name) in removed


def test_install_service_removes_legacy_units(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    d = svc.unit_dir()
    d.mkdir(parents=True)
    legacy = d / f"{svc.PREFIX}-stale-dead0000.service"
    legacy.write_text("x")

    info = svc.install_service(python="/usr/bin/python3")

    assert str(legacy) in info["removed_legacy"]
    assert not legacy.exists()
    assert (d / f"{svc.PREFIX}.service").exists()  # the new per-user unit was written
