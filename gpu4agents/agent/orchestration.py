"""Caps that bound a `gpu spawn-claude` orchestration tree.

An orchestrator dispatches executors, each of which spends the user's Anthropic
account. Left unbounded, a stuck criterion or a recursive task could spawn an
endless, expensive tree. These limits are enforced in code, not left to the
doctrine's good behaviour:

- **Depth**: the operator starts an orchestrator; it may spawn executors; an
  executor may not spawn anything. A tree is at most two `spawn-claude` levels.
- **Count and concurrency**: at most ``MAX_TOTAL`` executors over a mission and
  ``MAX_CONCURRENT`` at once, tracked in a per-mission file under ``$GPU_HOME``.
- **Budget**: the orchestrator session is capped at ``DEFAULT_BUDGET_USD`` and
  each executor at an equal share, so the whole mission cannot exceed the cap.

The marker env vars are deliberately NOT ``JAMBU_``-prefixed: ``anthropic_child_env``
scrubs that prefix, and these must survive into the child to bound it.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
from pathlib import Path

from ..core.errors import ConfigError
from ..core.paths import gpu_home

DEPTH_ENV = "GPU4AGENTS_SPAWN_DEPTH"
MISSION_ENV = "GPU4AGENTS_MISSION_ID"
BASE_URL_ENV = "GPU4AGENTS_SPAWN_BASE_URL"

MAX_SPAWN_DEPTH = 2          # refuse a spawn once the parent is already this deep
MAX_CONCURRENT = 3
MAX_TOTAL = 10
DEFAULT_BUDGET_USD = 20.0
EXECUTOR_BUDGET_USD = round(DEFAULT_BUDGET_USD / MAX_TOTAL, 2)


def current_depth(env: dict | None = None) -> int:
    env = os.environ if env is None else env
    try:
        return max(0, int(env.get(DEPTH_ENV, "0")))
    except (TypeError, ValueError):
        return 0


def check_spawn_allowed(*, is_orchestrator: bool, env: dict | None = None) -> None:
    """Refuse a spawn that would break the depth invariant, before any launch."""
    depth = current_depth(env)
    if depth >= MAX_SPAWN_DEPTH:
        raise ConfigError(
            f"refusing to spawn: already {depth} levels deep (max {MAX_SPAWN_DEPTH}); "
            "an executor must not dispatch more executors"
        )
    if is_orchestrator and depth >= 1:
        raise ConfigError(
            "refusing --role orchestrator inside a spawned session: only the top "
            "level starts an orchestrator, so a mission cannot nest orchestrators"
        )


class MissionCounter:
    """Per-mission total/running counts, shared across executor processes."""

    def __init__(self, mission_id: str) -> None:
        self._dir = gpu_home() / "spawn"
        self.path = self._dir / f"{mission_id}.json"

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {"total": 0, "running": 0}

    def reserve(self) -> None:
        """Claim one executor slot, or raise ConfigError when a cap is reached."""
        self._dir.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.seek(0)
                raw = handle.read()
                state = json.loads(raw) if raw.strip() else {"total": 0, "running": 0}
                if state.get("total", 0) >= MAX_TOTAL:
                    raise ConfigError(
                        f"mission executor budget reached ({MAX_TOTAL} total); stop and "
                        "report to the operator instead of dispatching more"
                    )
                if state.get("running", 0) >= MAX_CONCURRENT:
                    raise ConfigError(
                        f"too many executors at once ({MAX_CONCURRENT}); wait for one to "
                        "finish before dispatching another"
                    )
                state["total"] = state.get("total", 0) + 1
                state["running"] = state.get("running", 0) + 1
                handle.seek(0)
                handle.truncate()
                handle.write(json.dumps(state))
                handle.flush()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def release(self) -> None:
        """Give back a running slot (total is never decremented)."""
        if not self.path.exists():
            return
        with open(self.path, "a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.seek(0)
                raw = handle.read()
                state = json.loads(raw) if raw.strip() else {"total": 0, "running": 0}
                state["running"] = max(0, state.get("running", 0) - 1)
                handle.seek(0)
                handle.truncate()
                handle.write(json.dumps(state))
                handle.flush()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def new_mission_id() -> str:
    return secrets.token_hex(8)
