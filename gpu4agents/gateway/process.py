"""Local gateway process control: a free loopback port, and a pidfile that lets
`gpu gateway stop` and `gpu destroy` end the running gateway.

The gateway runs as a foreground `gpu gateway start`, which `gpu claude` starts
detached (a new session that outlives the exec into Claude Code). That process
writes its pid into ``.gpu/gateway.pid`` so a later command can find and stop it.
Unlike the systemd unit in ``service.py`` (install/uninstall, auto-restart), this
is the ad-hoc process a bare `gpu claude` leaves behind on the host.
"""

from __future__ import annotations

import os
import signal
import socket
import time
from pathlib import Path
from typing import Optional

from ..core.paths import project_state_dir

PIDFILE_NAME = "gateway.pid"


def free_loopback_port(host: str = "127.0.0.1") -> int:
    """A loopback port free right now: bind to :0, read the port, release it.

    There is a small window between this and the gateway binding it; the gateway
    reports a clear bind error if it loses the race, which is rare on loopback.
    """
    s = socket.socket()
    try:
        s.bind((host, 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


def pidfile_path(project_dir: Path) -> Path:
    return project_state_dir(Path(project_dir)) / PIDFILE_NAME


def write_pidfile(project_dir: Path, pid: Optional[int] = None) -> Path:
    """Record the gateway's pid (this process by default) in the project."""
    path = pidfile_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{pid if pid is not None else os.getpid()}\n")
    return path


def read_pidfile(project_dir: Path) -> Optional[int]:
    """The pid in the pidfile, or None if there is no readable pidfile."""
    path = pidfile_path(project_dir)
    try:
        return int(path.read_text().strip())
    except (FileNotFoundError, ValueError):
        return None


def clear_pidfile(project_dir: Path) -> None:
    try:
        pidfile_path(project_dir).unlink()
    except FileNotFoundError:
        pass


def _is_zombie(pid: int) -> bool:
    """True if the pid is a reaped-but-not-waited zombie (Linux /proc only).

    `gpu gateway stop` is not the gateway's parent, so a gateway it kills lingers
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
    """Whether a live process with this pid exists (a zombie does not count).

    Signal 0 probes existence without killing; a zombie still answers it, so we
    rule those out explicitly.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # it exists; it is just not ours to signal
    return not _is_zombie(pid)


def running_pid(project_dir: Path) -> Optional[int]:
    """The gateway's pid if it is recorded and still alive, else None."""
    pid = read_pidfile(project_dir)
    if pid is not None and is_running(pid):
        return pid
    return None


def stop_gateway(project_dir: Path, *, timeout: float = 5.0) -> dict:
    """Stop the project's gateway, best effort, and clear its pidfile.

    Returns what happened so a caller (``gpu destroy``) can report it without
    letting a stubborn gateway block anything: ``was_running`` (a live process
    was found), ``stopped`` (it is gone now), ``pid``, and ``error`` on failure.
    """
    pid = read_pidfile(project_dir)
    if pid is None:
        return {"was_running": False, "stopped": False, "pid": None}
    if not is_running(pid):
        clear_pidfile(project_dir)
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
            # give the kernel a moment to reap it
            for _ in range(20):
                if not is_running(pid):
                    break
                time.sleep(0.1)
    except OSError as exc:
        return {"was_running": True, "stopped": False, "pid": pid, "error": str(exc)}
    stopped = not is_running(pid)
    if stopped:
        clear_pidfile(project_dir)
    return {"was_running": True, "stopped": stopped, "pid": pid, "signal": signalled}
