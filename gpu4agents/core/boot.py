"""Boot progress: a phase ladder read from what is observable, and a
history-calibrated estimate of how long the whole boot takes.

`gpu setup` either waits out the boot or returns early (`--no-wait`); either
way the machine keeps booting on its own (image pull, weight download, model
load). `gpu eta` and `gpu wait` read the current phase and estimate the time
left without blocking, so an agent can ask "is it ready yet?" instead of
holding a connection open for 5-15 minutes.

Readiness is decided by a single health probe of the model endpoint, not by
the launcher process being alive: the launcher starts at once and then spends
minutes downloading weights and loading the model, so "the process exists" is
not "the server answers".
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Optional

# The ordered phases a boot moves through. Off-ladder results ("none",
# "stopped", "failed") are returned by boot_phase but are not stages.
PHASES = ("provisioning", "booting", "downloading_weights", "loading_model", "ready")


def boot_phase(
    *,
    has_instance: bool,
    setup_active: bool,
    provider_terminal_failed: bool,
    provider_terminal_stopped: bool,
    provider_running: bool,
    watchdog_reachable: bool,
    healthy: Optional[bool],
    saved_ready: bool,
    has_services: bool,
    fetching: bool,
    runtime_exited: bool,
    engine_none: bool,
) -> tuple[str, bool, bool]:
    """Map the observable signals to ``(phase, ready, failed)``.

    ``healthy`` is the result of probing the model endpoint (True/False, or None
    when there is nothing to probe - a bare ``engine: none`` machine, or no
    endpoint yet). ``saved_ready`` is the saved state already marked READY with
    the startup grace over - the readiness signal for a bare machine or a
    disabled watchdog. ``setup_active`` means a setup is running right now (it
    holds the store lock), so the saved provider state may be stale and a dead
    runtime is transient (the setup will retry or fail for good), not terminal.
    """
    if not has_instance:
        # A running setup that has not created the instance yet still counts as
        # provisioning, so `gpu wait` does not bail out as if nothing is coming.
        return ("provisioning" if setup_active else "none", False, False)

    # A provider that gave up is terminal. A dead model server is terminal only
    # when no setup is in flight - mid-setup a host can die and be retried.
    if provider_terminal_failed or (runtime_exited and not setup_active):
        return ("failed", False, True)

    # Ready is the model answering its health URL - but a healthy primary is not
    # the whole story when there are secondary services: they come up during
    # setup, and the saved READY state (startup grace over) is what proves they
    # are up. A bare engine:none machine has no primary to probe, so the saved
    # state is the signal, or (with nothing to wait on) a reachable watchdog.
    if engine_none:
        ready = saved_ready or (watchdog_reachable and not has_services)
    else:
        ready = healthy is True and (not has_services or saved_ready)
    if ready:
        return ("ready", True, False)

    # A reachable watchdog proves the box is up, whatever the saved state says -
    # this is the busy-lock and restart-from-stopped case, where no reconcile ran.
    if watchdog_reachable:
        return ("downloading_weights" if fetching else "loading_model", False, False)

    # No watchdog yet. Only now may a terminal saved state be trusted, and only
    # when no setup is in flight to contradict it.
    if provider_terminal_stopped and not setup_active:
        return ("stopped", False, False)
    if provider_running:
        return ("booting", False, False)
    return ("provisioning", False, False)


class BootHistory:
    """Past successful boot durations for this project, in ``.gpu/``.

    The estimate is the median of the most recent boots for the same model:
    robust to one slow host, and it learns the real time this model takes. Each
    entry also stores the GPU and whether it was a cold boot or a restart, for
    finer estimates later.
    """

    def __init__(self, directory: Path, keep: int = 20) -> None:
        self.path = Path(directory) / "boot_history.json"
        self.keep = keep

    def _load(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return []
        if not isinstance(data, list):
            return []
        clean = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            seconds = entry.get("seconds")
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
                continue
            if not math.isfinite(seconds) or seconds <= 0:
                continue
            clean.append(entry)
        return clean

    def record(self, seconds: float, *, gpu: str = "", model: str = "", kind: str = "cold") -> None:
        if not math.isfinite(seconds) or seconds <= 0:
            return
        entries = self._load()
        entries.append(
            {"seconds": round(float(seconds), 1), "gpu": gpu, "model": model, "kind": kind}
        )
        entries = entries[-self.keep :]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(entries))
        except OSError:
            pass

    def estimate(
        self, *, model: Optional[str] = None, kind: Optional[str] = None
    ) -> Optional[float]:
        """Median past boot time, narrowed to the same model and kind when there
        is history for them. A cold boot and a one-minute restart are different
        animals, so they never average together when the kind is known."""
        entries = self._load()
        if not entries:
            return None
        if kind:
            # A hard filter: a cold boot never estimates a restart, nor the
            # reverse. With no history of this kind, say so (None) so the caller
            # falls back to the kind's fixed default, not the other kind's times.
            entries = [e for e in entries if e.get("kind") == kind]
            if not entries:
                return None
        if model:
            same = [e for e in entries if e.get("model") == model]
            if same:
                entries = same
        values = [float(e["seconds"]) for e in entries]
        return float(statistics.median(values))
