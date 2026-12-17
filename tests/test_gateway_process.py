"""Local gateway process control: free-port picking, pidfile, and stop.

The gateway runs as a foreground `gpu gateway start` that `gpu claude` launches
detached. These helpers let `gpu gateway stop` and `gpu destroy` find and end
that process by the pidfile it writes in the project's .gpu/ directory.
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
    # it was actually free: we can bind it ourselves right now
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.close()


def test_stop_gateway_with_no_pidfile_reports_nothing_running(tmp_path):
    result = proc.stop_gateway(tmp_path)
    assert result["was_running"] is False
    assert result["stopped"] is False
    assert result["pid"] is None


def test_stop_gateway_kills_a_running_process(tmp_path):
    child = subprocess.Popen(["sleep", "30"])
    proc.write_pidfile(tmp_path, child.pid)
    try:
        result = proc.stop_gateway(tmp_path, timeout=5.0)
        assert result["was_running"] is True
        assert result["stopped"] is True
        assert result["pid"] == child.pid
        child.wait(timeout=5)
        assert not _alive(child.pid)
        assert proc.read_pidfile(tmp_path) is None  # cleared on stop
    finally:
        if _alive(child.pid):
            child.kill()
            child.wait()


def test_stop_gateway_clears_a_stale_pidfile(tmp_path):
    # a pid that has already exited: nothing to kill, but the file must go
    child = subprocess.Popen(["true"])
    child.wait()
    proc.write_pidfile(tmp_path, child.pid)
    result = proc.stop_gateway(tmp_path)
    assert result["was_running"] is False
    assert result["stopped"] is False
    assert proc.read_pidfile(tmp_path) is None
