"""Talk to the `gpu` CLI on this host: live truth, logs, offers, and the
control actions (rent / stop / destroy / lock / restart-proxy).

Shelling out to `gpu` keeps the dashboard multi-provider for free — every
provider the CLI supports works here — and means a control action runs the
exact same code path as the terminal. The runner is injectable so tests never
spawn a process. This module is used only when the dashboard runs with
credentials (control mode); read-only mode never calls it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

# run(args, cwd, timeout, input) -> (returncode, stdout, stderr)
Runner = Callable[..., tuple[int, str, str]]


def _gpu_bin() -> str:
    return os.environ.get("GPU_BIN") or shutil.which("gpu") or "gpu"


def _default_run(
    args: list[str], cwd: Optional[str] = None, timeout: float = 60.0, input: Optional[str] = None
) -> tuple[int, str, str]:
    proc = subprocess.run([_gpu_bin(), *args], cwd=cwd, input=input, capture_output=True,
                          text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


def live_ids(run: Runner = _default_run) -> Optional[set]:
    """The set of instance ids the provider reports alive, or None if it could
    not be read (no credentials, error) — the caller then shows 'unverified'."""
    try:
        code, out, _ = run(["--json", "ls"], None, 40.0)
        if code != 0:
            return None
        data = json.loads(out or "{}")
        # `gpu --json ls` keys the id as "instance_id"; tolerate "id" too.
        ids = set()
        for inst in data.get("instances", []):
            iid = inst.get("instance_id", inst.get("id"))
            if iid is not None:
                ids.add(str(iid))
        return ids
    except Exception:  # noqa: BLE001 - unverifiable is None, never a crash
        return None


def offers(cwd: Optional[str] = None, run: Runner = _default_run) -> list[dict[str, Any]]:
    code, out, err = run(["--json", "offers"], cwd, 60.0)
    if code != 0:
        raise RuntimeError(err or out or "offers failed")
    data = json.loads(out or "{}")
    return data.get("offers", data if isinstance(data, list) else [])


def logs(project_dir: str, run: Runner = _default_run, lines: int = 200) -> str:
    code, out, err = run(["logs", "--lines", str(lines)], str(project_dir), 40.0)
    return out or err or "(no logs)"


def providers_status(cwd: Optional[str] = None, run: Runner = _default_run) -> list[dict[str, Any]]:
    """`gpu providers`'s capability/credential matrix - read-only, no secret in it."""
    code, out, err = run(["--json", "providers"], cwd, 30.0)
    if code != 0:
        raise RuntimeError(err or out or "providers failed")
    return json.loads(out or "{}").get("providers", [])


# --- global actions (account-wide, no project) -------------------------------

def save_credential(provider_name: str, key: str, run: Runner = _default_run) -> dict:
    """Pipe the key to `gpu login --stdin` on the host's own stdin, the same
    way a person typing it into their own terminal would - it never rides in
    argv (visible to anyone on the box via `ps`) and this function never logs
    or returns it.
    """
    code, out, err = run(["--json", "login", "--provider", provider_name, "--stdin"], None, 30.0, f"{key}\n")
    if code != 0:
        # gpu login's own error text never includes the key it rejected; both
        # streams are safe to surface as-is (see cli/account.py: on failure it
        # raises before ever formatting the value into a message).
        raise RuntimeError(err or out or "login failed")
    return json.loads(out or "{}")


# --- control actions (each targets one project by its own directory) --------

def rent(project_dir: str, offer_id: str, run: Runner = _default_run) -> dict:
    code, out, err = run(["--json", "setup", "--offer", str(offer_id)], str(project_dir), 1200.0)
    if code != 0:
        raise RuntimeError(err or out or "setup failed")
    return {"rented": offer_id, "output": (out or err)[-2000:]}


def stop(project_dir: str, run: Runner = _default_run) -> dict:
    code, out, err = run(["stop"], str(project_dir), 180.0)
    if code != 0:
        raise RuntimeError(err or out or "stop failed")
    return {"stopped": True}


def destroy(project_dir: str, run: Runner = _default_run) -> dict:
    code, out, err = run(["destroy", "--yes"], str(project_dir), 300.0)
    if code != 0:
        raise RuntimeError(err or out or "destroy failed")
    return {"destroyed": True}


def lock(project_dir: str, run: Runner = _default_run) -> dict:
    code, out, err = run(["lock"], str(project_dir), 60.0)
    if code != 0:
        raise RuntimeError(err or out or "lock failed")
    return {"locked": True}


def switch_provider(
    project_dir: str, provider_name: str, profile: Optional[str] = None,
    force: bool = False, run: Runner = _default_run,
) -> dict:
    args = ["--json", "providers", "switch", provider_name]
    if profile:
        args += ["--profile", profile]
    if force:
        args.append("--force")
    code, out, err = run(args, str(project_dir), 30.0)
    if code != 0:
        raise RuntimeError(err or out or "switch failed")
    return json.loads(out or "{}")
