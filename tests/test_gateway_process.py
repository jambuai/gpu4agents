"""The one gateway daemon's process control: free-port picking, user-level
pidfile, listen config, and stop. GPU_HOME is isolated per test (conftest).
"""

from __future__ import annotations

import os
import socket
import subprocess

from gpu4agents.gateway import process as proc


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_free_loopback_port_is_currently_bindable():
    port = proc.free_loopback_port()
    assert isinstance(port, int) and 1024 < port < 65536
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.close()


def test_user_listen_defaults_then_persists():
    assert proc.user_listen() == proc.DEFAULT_LISTEN
    proc.set_user_listen("127.0.0.1:12345")
    assert proc.user_listen() == "127.0.0.1:12345"
    assert proc.listen_host_port() == ("127.0.0.1", 12345)


def test_stop_gateway_with_no_pidfile_reports_nothing_running():
    result = proc.stop_gateway()
    assert result["was_running"] is False
    assert result["stopped"] is False
    assert result["pid"] is None


def test_stop_gateway_kills_a_running_process():
    child = subprocess.Popen(["sleep", "30"])
    proc.write_pidfile(child.pid)
    try:
        result = proc.stop_gateway(timeout=5.0)
        assert result["was_running"] is True
        assert result["stopped"] is True
        assert result["pid"] == child.pid
        child.wait(timeout=5)
        assert not _alive(child.pid)
        assert proc.read_pidfile() is None  # cleared on stop
    finally:
        if _alive(child.pid):
            child.kill()
            child.wait()


def test_stop_gateway_clears_a_stale_pidfile():
    child = subprocess.Popen(["true"])
    child.wait()
    proc.write_pidfile(child.pid)
    result = proc.stop_gateway()
    assert result["was_running"] is False
    assert result["stopped"] is False
    assert proc.read_pidfile() is None
