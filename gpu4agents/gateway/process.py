"""Control the one local gateway daemon: its listen address, a free port, and a
pidfile that lets `gpu gateway stop` end it.

The multiplexing gateway is a single per-user process (``gpu gateway start``),
not one per project. It records its pid in ``$GPU_HOME/gateway.pid`` and reads
its listen address from ``$GPU_HOME/gateway.json`` (default 127.0.0.1:18090).
``gpu claude`` starts it detached when it is not already up. Unlike the systemd
unit in ``service.py`` (install/uninstall, auto-restart), this is the ad-hoc
process a bare `gpu claude` leaves running on the host.
"""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import time
from pathlib import Path
from typing import Optional

from ..core.paths import gpu_home

PIDFILE_NAME = "gateway.pid"
CONFIG_NAME = "gateway.json"
DEFAULT_LISTEN = "127.0.0.1:18090"


def gateway_kind(host: str, port: int, timeout: float = 2.0) -> Optional[str]:
    """What is listening on ``host:port``: ``"multiplex"`` (a >=0.22 daemon),
    ``"single"`` (a legacy single-project daemon, or nothing identifying), or
    ``None`` when nothing answers. Read from the ``X-Gpu4agents-Gateway`` header
    a 200 on ``HEAD /`` carries; a 200 without it is a pre-0.22 daemon."""
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.request("HEAD", "/")
        resp = conn.getresponse()
        status = resp.status
        marker = resp.getheader("X-Gpu4agents-Gateway")
        conn.close()
    except OSError:
        return None
    if status != 200:
        return None
    return marker or "single"


def free_loopback_port(host: str = "127.0.0.1") -> int:
    """A loopback port free right now: bind to :0, read the port, release it."""
    s = socket.socket()
    try:
        s.bind((host, 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


def _config_path() -> Path:
    return gpu_home() / CONFIG_NAME


def user_listen() -> str:
    """The daemon's listen address (``host:port``), from config or the default."""
    try:
        data = json.loads(_config_path().read_text())
        listen = data.get("listen")
        if isinstance(listen, str) and ":" in listen:
            return listen
    except (OSError, ValueError):
        pass
    return DEFAULT_LISTEN


def listen_host_port(listen: Optional[str] = None) -> tuple[str, int]:
    addr = listen or user_listen()
    host, _, port = addr.rpartition(":")
    if not host or not port.isdigit():
        raise ValueError(f"gateway listen must be host:port, got {addr!r}")
    return host, int(port)


def set_user_listen(listen: str) -> None:
    """Persist the daemon's listen address."""
    listen_host_port(listen)  # validate
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"listen": listen}) + "\n")


def pidfile_path() -> Path:
    return gpu_home() / PIDFILE_NAME


def write_pidfile(pid: Optional[int] = None) -> Path:
    """Record the daemon's pid (this process by default)."""
    path = pidfile_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{pid if pid is not None else os.getpid()}\n")
    return path


def read_pidfile() -> Optional[int]:
    """The pid in the pidfile, or None if there is no readable pidfile."""
    try:
        return int(pidfile_path().read_text().strip())
    except (FileNotFoundError, ValueError):
        return None


def clear_pidfile() -> None:
    try:
        pidfile_path().unlink()
    except FileNotFoundError:
        pass


def _is_zombie(pid: int) -> bool:
    """True if the pid is a reaped-but-not-waited zombie (Linux /proc only).

    `gpu gateway stop` is not the daemon's parent, so a daemon it kills lingers
    as a zombie under whoever launched it until that parent reaps it. A zombie
    serves nothing, so it must read as stopped, not still-running.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False  # no /proc (non-Linux) or already gone: not a zombie
    # "pid (comm) state ..." — comm may hold spaces/parens, so split after the last ')'
    state = stat[stat.rfind(")") + 1 :].split()
    return bool(state) and state[0] == "Z"


def is_running(pid: int) -> bool:
    """Whether a live process with this pid exists (a zombie does not count)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # it exists; it is just not ours to signal
    return not _is_zombie(pid)


def running_pid() -> Optional[int]:
    """The daemon's pid if it is recorded and still alive, else None."""
    pid = read_pidfile()
    if pid is not None and is_running(pid):
        return pid
    return None


def pid_is_gateway(pid: int) -> bool:
    """True only when the live ``pid`` is actually a gpu gateway process (its
    cmdline runs ``gpu ... gateway``). A pidfile can go stale and the OS reuse
    its pid for something unrelated; confirming the cmdline keeps us from
    killing that process when deciding a legacy daemon is "ours". No /proc
    (non-Linux) means we cannot confirm, so we say no."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    cmd = raw.replace(b"\x00", b" ").decode("utf-8", "replace").lower()
    return "gateway" in cmd and ("gpu4agents" in cmd or "gpu" in cmd)


def stop_gateway(*, timeout: float = 5.0) -> dict:
    """Stop the gateway daemon, best effort, and clear its pidfile.

    Returns what happened: ``was_running`` (a live process was found),
    ``stopped`` (it is gone now), ``pid``, and ``error`` on failure.
    """
    pid = read_pidfile()
    if pid is None:
        return {"was_running": False, "stopped": False, "pid": None}
    if not is_running(pid):
        clear_pidfile()
        return {"was_running": False, "stopped": False, "pid": pid}
    try:
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not is_running(pid):
                break
            time.sleep(0.1)
        signalled = "TERM"
        if is_running(pid):
            os.kill(pid, signal.SIGKILL)
            signalled = "KILL"
            for _ in range(20):
                if not is_running(pid):
                    break
                time.sleep(0.1)
    except OSError as exc:
        return {"was_running": True, "stopped": False, "pid": pid, "error": str(exc)}
    stopped = not is_running(pid)
    if stopped:
        clear_pidfile()
    return {"was_running": True, "stopped": stopped, "pid": pid, "signal": signalled}
