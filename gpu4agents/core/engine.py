"""Orchestration engine.

Owns the flows in spec sections 15-18 and 23: provisioning, run, status,
reconciliation, idempotency and cleanup. It knows about the provider
*contract* and about capabilities - never about a specific provider.
"""

from __future__ import annotations

import json
import re
import secrets
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

from .. import watchdog as watchdog_pkg
from ..providers.base import GPUProvider
from ..providers.registry import load_builtin_providers
from ..runtime import runtime_registry
from ..runtime.base import ENDPOINT_NAME, HOST_NETWORK_FAILURE_PATTERN, ModelRuntime, image_tag, max_cuda
from ..watchdog.builder import build_agent_config, build_agent_source, build_onstart_script
from . import boot
from . import events as ev
from . import policy
from . import beacon as beacon_mod
from .beacon import WatchdogClient, WatchdogUnavailable
from .config import RuntimeConfig
from .credentials import CredentialResolver
from .durations import format_duration
from .errors import (
    AccountMismatchError,
    BudgetExceededError,
    CapacityUnavailableError,
    ConfigError,
    HealthTimeout,
    HostFailure,
    JambuError,
    LockBusy,
    ProviderError,
    RuntimeStartupError,
    StateError,
    UnsupportedCapabilityError,
    WorkloadFailed,
)
from .events import EventLog
from .execution import ExecutionManager, Heartbeat
from .health import probe as health_probe, wait_for_healthy
from ..runtime.service import SERVICE_LABEL
from .job import (
    JobClient,
    JobRecords,
    LOG_POLL_S,
    OUTPUTS_DIRNAME,
    build_bundle,
    load_manifest,
    new_job_id,
)
from .durations import parse_duration
from .models import (
    ComputeSpec,
    GpuSpec,
    Instance,
    InstanceState,
    JAMBU_LABEL_PREFIX,
    ValidationResult,
    Workload,
    is_jambu_label,
)
from .hosts import BadHosts
from .state import RuntimeState, StateStore, WatchdogInfo, WorkloadRecord, to_iso, utc_now

Echo = Callable[[str], None]


def _serving_load(last_probe: Any) -> Optional[dict]:
    """Compact serving load from the watchdog's prometheus probe: requests
    running/waiting and KV-cache fill. Reads vLLM and llama.cpp gauge names, so
    whichever engine is serving, `gpu status` shows the same shape. ``None`` when
    there is no probe (no watchdog, or an engine with no /metrics). A multi-probe
    payload (one per endpoint) is summed for requests and max'd for cache fill.
    """
    if not last_probe:
        return None
    entries = last_probe if isinstance(last_probe, list) else [last_probe]
    running = waiting = 0.0
    cache: Optional[float] = None
    seen = False
    for entry in entries:
        values = (entry or {}).get("values") or {}
        for name, val in values.items():
            if name.endswith("num_requests_running") or name.endswith("requests_processing"):
                running += val; seen = True
            elif name.endswith("num_requests_waiting") or name.endswith("requests_deferred"):
                waiting += val; seen = True
            elif name.endswith("gpu_cache_usage_perc") or name.endswith("kv_cache_usage_ratio"):
                cache = val if cache is None else max(cache, val)
                seen = True
    if not seen:
        return None
    return {
        "requests_running": int(running),
        "requests_waiting": int(waiting),
        "kv_cache_pct": round(cache * 100, 1) if cache is not None else None,
    }

_HOST_NETWORK_FAILURE = re.compile(HOST_NETWORK_FAILURE_PATTERN)

# The weight fetcher the watchdog loads (POST /extend) before the server starts.
FETCH_EXTENSION_NAME = "fetch"
FETCH_EXTENSION_PATH = Path(watchdog_pkg.__file__).resolve().parent / "fetch_ext.py"
# The bandwidth floor aims to bring the weights in this long, and never asks
# for more than FETCH_FLOOR_MAX_MBPS. The host's link is the ceiling: 55.6 GB
# took 494 s on an 864 Mbps host and 52 s on an 8 Gbps one. On 2026-11-21 the
# cheapest 80 GB offer cost the same at >=5000 Mbps as at >=500.
FETCH_TARGET_S = 90.0
FETCH_FLOOR_MAX_MBPS = 5000.0
# While the fetch runs, the provider is asked about the machine this often.
PROVIDER_CHECK_S = 15.0
# How long a parked machine (lifecycle.park) gets to come back before setup
# gives up on it and rents a new one. A restart measured 41 s.
PARK_RESTART_S = 120.0

# A pull stuck retrying a layer: its countdown changes, but it is no progress.
_PULL_RETRY = re.compile(r"\bretrying\b", re.IGNORECASE)

# Where `gpu logs --source` reads from: the watchdog serves the instance files.
LOG_SOURCES = ("runtime", "onstart", "watchdog", "provider")
# Runtime log lines quoted in the error when the model server dies at boot.
STARTUP_FAILURE_LOG_LINES = 30
# First-boot estimate before this project has any history, in seconds. Measured
# first boots ranged ~320-730s across cards (H200 FP8, RTX PRO 6000, RTX 3090);
# the median sits near here and history replaces it after the first success.
DEFAULT_BOOT_ESTIMATE_S = 600.0
# A restart from stopped reuses the pulled image and downloaded weights, so it
# is about a minute, not a cold boot. Used when there is no restart history yet.
DEFAULT_RESTART_ESTIMATE_S = 60.0
# Short, single-shot health probe `gpu eta` uses to decide readiness; it must
# not turn a status read into a long wait.
HEALTH_PROBE_S = 3.0
# The next action to offer for each boot phase, so `gpu eta`/`gpu wait` never
# show a problem without the command that resolves it.
# A boot that runs past this multiple of its estimate is very likely stuck on a
# slow host (a slow image pull is the usual cause); `gpu eta` says so and points
# at the way out rather than claiming "99%" forever.
STALLED_FACTOR = 2.0
_ETA_STALLED_NEXT = (
    "this boot has run past about twice its estimate - a slow host is likely. "
    "`gpu destroy` then `gpu setup` tries another offer."
)
_ETA_NEXT = {
    "none": "run `gpu setup` to provision a machine.",
    # Before the watchdog answers there is no container and no onstart log yet,
    # so `gpu logs` errors; point at the non-blocking watch instead.
    "provisioning": "wait; `gpu eta` tracks it, or `gpu wait --ready` blocks until ready.",
    "booting": "wait; `gpu eta` tracks it, or `gpu wait --ready` blocks until ready.",
    "downloading_weights": "wait; `gpu logs --source onstart` shows the download.",
    "loading_model": "wait; `gpu logs --source runtime` shows the model load.",
    "ready": (
        "connect with `gpu env` or run work with `gpu run`; it idle-shuts-down "
        "if left unused (`gpu lock --for 2h` holds it, `gpu status` shows the timer)."
    ),
    "stopped": "run `gpu setup` to restart it (about a minute).",
    "failed": "see `gpu logs --source runtime`; `gpu destroy` if an instance remains.",
}
# How long read-only commands wait for a busy lock before reporting the last
# saved state instead: a setup holds it for the whole boot, often 10+ minutes.
READ_LOCK_WAIT_S = 3.0


def _noop(_message: str) -> None:
    return None


def _pull_progress(message: Optional[str]) -> Optional[str]:
    """The provider's boot message when it shows the pull moving, else None.

    Vast reports the image pull's latest line (``<layer>: Download complete``,
    ``<layer>: Pull complete``). A new line means a layer moved; the same line,
    no line, or a retry countdown means it did not.
    """
    text = (message or "").strip()
    if not text or _PULL_RETRY.search(text):
        return None
    return text


class Engine:
    def __init__(
        self,
        config: RuntimeConfig,
        provider: Optional[GPUProvider] = None,
        echo: Optional[Echo] = None,
        credentials: Optional[CredentialResolver] = None,
        *,
        state_dir: Optional[Path] = None,
        slot: Optional[str] = None,
    ) -> None:
        self.config = config
        if slot is not None and not re.fullmatch(r"[a-z0-9]+", slot):
            raise ValueError(f"slot must match [a-z0-9]+, got {slot!r}")
        self.slot = slot
        self.echo = echo or _noop
        self.credentials = credentials or CredentialResolver(
            config.project_dir, profile=config.provider.profile
        )
        registry = load_builtin_providers()
        self.provider = provider or registry.get(config, self.credentials)
        self.runtime: ModelRuntime = runtime_registry.get(config)
        self.runtime.provider_image = self.provider.preferred_images.get(self.runtime.engine)
        self.store = StateStore(state_dir if state_dir is not None else config.state_dir)
        self.events = EventLog(self.store.logs_dir).bind(provider=self.provider.name)
        # Whether the last reconcile read the watchdog's state. Traffic activity
        # lives only on the instance, so without it the local idle clock lies.
        self.watchdog_read = False
        # Set when the last reconcile could not ask the provider (status is stale).
        self.provider_error: Optional[str] = None
        # The offer quoted for this setup (pinned with --offer, else the
        # cheapest match when setup searched) and the cheapest last seen.
        self.quote: Optional[dict[str, Any]] = None
        self._cheapest = None
        # Size of the weights the server will load (None: unknown), looked up once.
        self._weights_bytes: Optional[int] = None
        self._weights_looked_up = False
        # True once the watchdog accepted a weight fetch for this setup.
        self._fetching = False

    # ------------------------------------------------------------------
    # policy plumbing
    # ------------------------------------------------------------------

    def policy_config(self, hourly_cost_usd: Optional[float] = None) -> policy.PolicyConfig:
        caps = self.provider.capabilities
        cfg = self.config
        pooled = bool(self.slot and cfg.queue)
        return policy.PolicyConfig(
            idle_timeout_s=cfg.idle_timeout_s,
            max_lifetime_s=cfg.queue.max_machine_lifetime_s if pooled else cfg.max_lifetime_s,
            heartbeat_grace_s=cfg.heartbeat_grace_s,
            auto_stop=cfg.lifecycle.auto_stop,
            auto_destroy=cfg.lifecycle.auto_destroy,
            allow_indefinite_lock=cfg.lifecycle.allow_indefinite_lock,
            stop_supported=caps.stop,
            destroy_supported=caps.destroy,
            stop_eliminates_billing=caps.stop_eliminates_billing,
            hourly_cost_usd=hourly_cost_usd,
            max_session_cost_usd=None if pooled else cfg.budget.max_session_cost_usd,
            stopped_ttl_s=cfg.stopped_ttl_s,
            keep_disk=cfg.lifecycle.keep_disk,
            deadline_enforced=pooled,
        )

    def snapshot(self, state: RuntimeState) -> policy.Snapshot:
        now = utc_now()
        return policy.Snapshot(
            now=now,
            created_at=state.created_at or now,
            last_activity=state.last_activity or state.created_at or now,
            workloads=[w.to_policy() for w in state.workloads.values()],
            starting=state.starting,
            locked=state.locked,
            locked_until=state.locked_until,
            provider_state=state.state,
            session_started_at=state.session_started_at,
            stopped_since=state.stopped_since,
        )

    def _idle_blind(self, state: RuntimeState) -> bool:
        """True when only the unreachable watchdog knows about recent activity.

        Inference traffic is counted on the instance; the local last_activity
        never sees it. Judging idleness from it would stop a serving endpoint,
        so the CLI leaves the idle rule to the watchdog. max_lifetime, the
        budget and stopped_ttl still apply.
        """
        return (
            self.config.lifecycle.watchdog.enabled
            and state.watchdog.installed
            and not self.watchdog_read
            # A stopped machine has no watchdog to reach and no idle to judge.
            and InstanceState(state.state).is_billable_compute
        )

    def beacon(self, state: RuntimeState) -> Optional[WatchdogClient]:
        info = state.watchdog
        if not info.installed or not info.url:
            return None
        return WatchdogClient(info.url, info.token)

    # ------------------------------------------------------------------
    # validate (spec section 15, steps 1-5)
    # ------------------------------------------------------------------

    def validate(self, check_provider: bool = True) -> ValidationResult:
        result = ValidationResult()
        cfg = self.config

        if cfg.lifecycle.idle_timeout is None and cfg.lifecycle.max_lifetime is None:
            result.error(
                "lifecycle needs at least one of idle_timeout or max_lifetime; "
                "without a bound an abandoned GPU bills forever",
                "lifecycle",
            )
        if not cfg.lifecycle.auto_stop and not cfg.lifecycle.auto_destroy:
            result.warn(
                "auto_stop and auto_destroy are both false: the guard will report "
                "but never shut anything down",
                "lifecycle",
            )
        if not cfg.lifecycle.watchdog.enabled:
            result.warn(
                "lifecycle.watchdog.enabled is false: shutdown depends on this CLI "
                "staying alive (spec section 14)",
                "lifecycle.watchdog",
            )
        if cfg.lifecycle.allow_indefinite_lock:
            result.warn(
                "allow_indefinite_lock is true: a forgotten lock defeats cost protection",
                "lifecycle.allow_indefinite_lock",
            )
        if cfg.budget.max_hourly_cost_usd is None:
            result.warn("no budget.max_hourly_cost_usd set", "budget")
        if (
            not self.provider.capabilities.stop_eliminates_billing
            and cfg.lifecycle.keep_disk
            and cfg.stopped_ttl_s is None
            and not cfg.lifecycle.auto_destroy
        ):
            result.warn(
                f"a stopped {self.provider.display_name} instance still bills storage, and "
                "with lifecycle.stopped_ttl disabled and auto_destroy false nothing ever "
                "removes it; set lifecycle.stopped_ttl (e.g. 24h)",
                "lifecycle.stopped_ttl",
            )

        if cfg.lifecycle.park and not self.provider.capabilities.stop_eliminates_billing:
            try:
                from ..cli import timer as timer_mod

                timer_on = timer_mod.is_installed()
            except Exception:  # noqa: BLE001 - an unknown platform: say it anyway
                timer_on = False
            if not timer_on:
                result.warn(
                    f"lifecycle.park keeps a stopped {self.provider.display_name} machine billing "
                    f"its disk, and only the sweep timer removes it after {cfg.lifecycle.park}; "
                    "without it the machine bills until `gpu destroy`. Run "
                    "`gpu sweep --install-timer`",
                    "lifecycle.park",
                )

        from .model_inspect import known_vram_floor

        floor = known_vram_floor(cfg.model.id or "") if cfg.runtime.engine != "none" else None
        if floor and cfg.compute.gpu.min_vram_gb < floor[0]:
            result.warn(
                f"compute.gpu.min_vram_gb is {cfg.compute.gpu.min_vram_gb}, but {cfg.model.id} needs "
                f"about {floor[0]} GB at its peak ({floor[1]} GB to be safe at high resolution, "
                "e.g. 1344x768 and up). Size for the peak, not the weights",
                "compute.gpu.min_vram_gb",
            )

        result.merge(self.runtime.validate())
        if cfg.runtime.engine != "none" and image_tag(self.runtime.image()) == "latest":
            result.warn(
                f"unpinned image '{self.runtime.image()}': the CUDA it needs can change "
                "under you (pin a tag such as "
                f"'{type(self.runtime).default_image}')",
                "compute.image",
            )

        if cfg.model.id and cfg.model.hf_token_env and not self.credentials.get(cfg.model.hf_token_env):
            result.warn(
                f"{cfg.model.hf_token_env} is not set; gated models will fail to download",
                "model.hf_token_env",
            )

        if check_provider:
            try:
                # The provider previews offers from config alone; hand it the
                # CUDA floor the runtime image adds, so validate sees what setup will.
                checked = cfg
                if self.cuda_min() != cfg.compute.gpu.cuda_min:
                    checked = cfg.model_copy(deep=True)
                    checked.compute.gpu.cuda_min = self.cuda_min()
                result.merge(self.provider.validate(checked))
            except JambuError as exc:
                result.error(str(exc), "provider")
        return result

    # ------------------------------------------------------------------
    # reconciliation (spec section 18)
    # ------------------------------------------------------------------

    @staticmethod
    def _last_seen(state: RuntimeState) -> Optional[float]:
        """The latest moment the machine was known to exist."""
        evidence = [
            state.last_seen,
            state.watchdog.last_contact,
            state.last_activity,
            state.session_started_at,
            state.created_at,
        ]
        known = [ts for ts in evidence if ts is not None]
        return max(known) if known else None

    def _why_missing(self, state: RuntimeState) -> Optional[tuple[str, float]]:
        """The first of this project's rules due after the machine was last seen.

        A destroyed machine leaves nothing to ask: the provider forgets it and
        the watchdog went with it. What can be said is which rule (idle_timeout,
        max_lifetime, the budget) the watchdog would have acted on first, and
        from when, given what was last known. Judging the rules as of *now*
        blames whichever wins the policy's priority today (max_lifetime, days
        later), not the one that came due first. Returns (reason, due_at), or
        None when no rule was due: something else ended it.
        """
        if not self.config.lifecycle.watchdog.enabled or not (
            state.watchdog.installed or state.watchdog.token
        ):
            return None
        if state.state in (InstanceState.STOPPED.value, InstanceState.DESTROYED.value):
            return None
        since = self._last_seen(state)
        now = utc_now()
        if since is None or since > now:
            return None
        cfg = self.policy_config(state.hourly_cost_usd)
        snapshot = self.snapshot(state)
        snapshot.provider_state = policy.READY
        snapshot.starting = False
        # The rules are monotonic in time; a minute is finer than the guard's tick.
        step = max(60.0, (now - since) / 20000.0)
        at = since
        while True:
            snapshot.now = at
            decision = policy.evaluate(snapshot, cfg)
            if decision.action == policy.ACTION_DESTROY:
                return decision.reason, at
            if decision.terminates:
                return None  # only a stop was due: a stopped machine still exists
            if at >= now:
                return None
            at = min(now, at + step)

    def reconcile(self, state: Optional[RuntimeState] = None) -> RuntimeState:
        """Merge local state with provider truth. Repairs local state in place."""
        owns_lock = state is None
        if owns_lock:
            with self.store.process_lock():
                state = self.store.load()
                reconciled = self._reconcile(state)
                self.store.save(reconciled)
                return reconciled
        return self._reconcile(state)

    def _safe_account_id(self) -> Optional[str]:
        """The current key's provider account id, or None if it can't be read.
        Never raises: an unreadable account must not block a lifecycle command
        nor fabricate a mismatch."""
        try:
            return self.provider.account_id()
        except Exception:  # noqa: BLE001 - a blip is "unknown", not a mismatch
            return None

    def _assert_account(self, state: RuntimeState) -> None:
        """Refuse to act when this machine was created under a different provider
        account than the current key's. Silent when either id is unknown (so it
        degrades to the pre-0.22 behavior) or when they match (a key rotation
        keeps the same account id)."""
        recorded = getattr(state, "provider_account_id", None)
        if not recorded:
            return
        live = self._safe_account_id()
        if live and live != recorded:
            raise AccountMismatchError(
                f"this machine was created under {self.provider.name} account {recorded}, "
                f"but the current key is account {live}. Refusing to touch it: it may still "
                "be billing on the other account. Use that account's key, or check `gpu ls` there."
            )

    def _reconcile(self, state: RuntimeState) -> RuntimeState:
        self.watchdog_read = False
        self.provider_error = None
        if not state.instance_id:
            state.state = InstanceState.DESTROYED.value
            return state

        instance = state.instance or Instance(id=state.instance_id, provider=self.provider.name)
        try:
            status = self.provider.status(instance)
        except ProviderError as exc:
            self.events.emit(ev.PROVIDER_ERROR, operation="status", error=str(exc))
            # Keep local state (an API blip is not authoritative), but say so:
            # a cached "ready" must not pass for the provider's answer.
            self.provider_error = str(exc)
            return state

        previous = state.state
        if not status.exists:
            # The machine is invisible to this key. Before trusting that as
            # "gone", make sure this is even the right account: a provider shows
            # only its own instances, so another account's machine reads exactly
            # like a destroyed one. On a healthy (exists) machine this key owns
            # it, so no check (and no extra provider call) is needed.
            self._assert_account(state)
            likely = self._why_missing(state)
            instance_id = state.instance_id
            seen = self._last_seen(state)
            now = utc_now()
            upper = (
                round(state.hourly_cost_usd * state.accrued_billable_seconds(now) / 3600.0, 4)
                if state.hourly_cost_usd
                else None
            )
            # When it stopped billing is not observed. Best estimate: when the
            # first rule came due; otherwise the last time it was seen.
            ended_at = likely[1] if likely else seen
            state.clear_instance(InstanceState.DESTROYED.value, ended_at=ended_at)
            if likely:
                likely_reason = f"{likely[0]} (watchdog, due {to_iso(likely[1])} at the earliest)"
            else:
                likely_reason = (
                    "unknown: not this project's lifecycle rules (the provider console, "
                    "another tool, the host, or the account out of credit)"
                )
            self.events.emit(
                ev.STATE_RECONCILED,
                previous_state=previous,
                state=InstanceState.DESTROYED.value,
                reason="instance missing at provider",
                likely_reason=likely_reason,
                last_seen=to_iso(seen),
                ended_by=to_iso(ended_at),
                session_cost_usd=state.session_cost_usd,
                cost_if_ran_until_now_usd=upper,
                note="end time not observed; the provider's billing has the real figure",
            )
            if likely:
                self.events.emit(
                    ev.INSTANCE_DESTROYED,
                    instance_id=instance_id,
                    reason="unknown",
                    by="unknown",
                    likely_reason=likely[0],
                    likely_by="watchdog",
                    due_at=to_iso(likely[1]),
                    inferred=True,
                )
            return state

        current = status.instance or instance
        state.last_seen = utc_now()
        state.instance = current
        state.instance_id = current.id
        state.hourly_cost_usd = status.hourly_cost_usd or state.hourly_cost_usd
        if current.created_at:
            state.created_at = current.created_at
        endpoint = current.endpoint_url(ENDPOINT_NAME)
        if endpoint:
            state.endpoint = endpoint

        watchdog_url = current.endpoint_url("watchdog")
        if watchdog_url and state.watchdog.token:
            state.watchdog.url = watchdog_url
            state.watchdog.installed = True

        # The watchdog, when reachable, is the authority on activity.
        remote = None
        remote_terminated = False
        client = self.beacon(state)
        if client is not None:
            remote = client.try_state()
        if remote:
            self.watchdog_read = True
            state.watchdog.last_contact = utc_now()
            state.watchdog.last_error = None
            state.locked = bool(remote.get("locked"))
            state.locked_until = remote.get("locked_until")
            state.starting = bool(remote.get("starting"))
            if remote.get("last_activity"):
                state.last_activity = max(
                    state.last_activity or 0.0, float(remote["last_activity"])
                )
            # `terminated` is the watchdog's memory of having shut the machine
            # down. It survives a restart, so it is only a hint for when the
            # provider itself cannot say whether the instance runs.
            remote_terminated = bool(remote.get("terminated"))
            pulled = client.events(limit=200)
            if pulled:
                self.events.extend(pulled)
        elif state.watchdog.installed:
            state.watchdog.last_error = "unreachable"

        if status.state in (InstanceState.READY, InstanceState.BUSY, InstanceState.IDLE):
            # Provider truth first: a previous local STOPPED must not leak
            # into the derivation after the instance was restarted.
            state.state = status.state.value
            derived = policy.derive_state(self.snapshot(state), self.policy_config())
            state.state = derived if derived != InstanceState.UNKNOWN.value else status.state.value
        else:
            if status.state is InstanceState.UNKNOWN and remote_terminated:
                state.state = InstanceState.STOPPED.value
            else:
                state.state = status.state.value
            if state.state in (InstanceState.STOPPED.value, InstanceState.FAILED.value):
                # A stopped or failed machine's endpoint is dead; a restart gets
                # a new one. Drop it so nothing (`gpu eta`) probes an address
                # that may now answer for another tenant.
                state.endpoint = None
            if status.state in (InstanceState.STOPPED, InstanceState.FAILED):
                for record in state.workloads.values():
                    if record.state in ("running", "queued"):
                        record.state = "failed"
                        record.finished_at = utc_now()

        # Track actual billable time, not wall-clock time since creation - a
        # `status` checked long after auto-stop must not keep inflating cost.
        billable = InstanceState(state.state).is_billable_compute
        state.mark_billable(billable)
        if state.state == InstanceState.STOPPED.value:
            state.mark_stopped(ran_at=[current.created_at or None])
        elif billable and state.stopped_since is not None:
            # Restarted outside this CLI (web console, another machine): a new
            # session begins now.
            state.mark_session_start()
        elif billable and state.session_started_at is None:
            # A state file from before sessions existed: never grant it a
            # fresh max_lifetime, count from creation.
            state.session_started_at = state.created_at
        if state.hourly_cost_usd:
            state.session_cost_usd = round(
                state.hourly_cost_usd * state.accrued_billable_seconds() / 3600.0, 4
            )

        if previous != state.state:
            self.events.emit(
                ev.STATE_RECONCILED, previous_state=previous, state=state.state
            )
        return state

    # ------------------------------------------------------------------
    # setup (spec section 15)
    # ------------------------------------------------------------------

    def build_spec(self, onstart: str = "") -> ComputeSpec:
        cfg = self.config
        env = dict(self.runtime.env())
        hf_token = (
            self.credentials.get(cfg.model.hf_token_env) if cfg.model.hf_token_env else None
        )
        if hf_token:
            env["HF_TOKEN"] = hf_token
            env["HUGGING_FACE_HUB_TOKEN"] = hf_token
        return ComputeSpec(
            gpu=GpuSpec(
                min_vram_gb=cfg.compute.gpu.min_vram_gb,
                count=cfg.compute.gpu.count,
                name_filter=cfg.compute.gpu.name_filter,
                cuda_min=self.cuda_min(),
                compute_cap_min=self.compute_cap_min(),
            ),
            disk_gb=cfg.compute.disk_gb,
            min_ram_gb=cfg.compute.min_ram_gb,
            image=self.runtime.image(),
            ports=self._ports(),
            env=env,
            onstart=onstart,
            label=self._label(cfg),
            spot=cfg.compute.spot,
            region=cfg.compute.region,
            max_hourly_cost_usd=cfg.budget.max_hourly_cost_usd,
            min_download_mbps=self.download_floor_mbps(),
            provider_options=dict(cfg.provider.options),
        )

    def weights_bytes(self) -> Optional[int]:
        """Bytes the model server will load (vLLM and llama), from the Hub; None if unknown."""
        if self._weights_looked_up:
            return self._weights_bytes
        self._weights_looked_up = True
        engine = self.config.runtime.engine
        if engine not in ("vllm", "llama") or not self.config.model.id:
            return None
        from ..watchdog import fetch_ext

        token = ""
        if self.config.model.hf_token_env:
            token = self.credentials.get(self.config.model.hf_token_env) or ""
        try:
            found = fetch_ext.fetch_plan(
                self.config.model.id,
                self.config.model.revision or "main",
                engine,
                self.config.runtime.quant,
                token,
                timeout=10.0,
            )
        except Exception:  # noqa: BLE001 - offline, gated, renamed: no floor, nothing else
            return None
        self._weights_bytes = found.get("bytes_total")
        return self._weights_bytes

    def download_floor_mbps(self) -> Optional[float]:
        """Downlink for the weights to arrive in about FETCH_TARGET_S, capped."""
        size = self.weights_bytes()
        if not size:
            return None
        return round(min(FETCH_FLOOR_MAX_MBPS, size * 8 / FETCH_TARGET_S / 1e6))

    def _label(self, cfg: RuntimeConfig) -> str:
        fp = cfg.fingerprint()[:6]
        if self.slot:
            return f"{JAMBU_LABEL_PREFIX}{self._label_name()[:20]}-{self.slot}-{fp}"
        return f"{JAMBU_LABEL_PREFIX}{self._label_name()[:24]}-{fp}"

    def _label_name(self) -> str:
        cfg = self.config
        if cfg.serves_as_service:
            # One machine may serve several models over its life (redeploys).
            return f"serve-{cfg.runtime.engine}"
        return cfg.model.id.split("/")[-1] or "jobs"

    def cuda_min(self) -> Optional[str]:
        """The stricter of compute.gpu.cuda_min and what the runtime image needs."""
        configured = self.config.compute.gpu.cuda_min
        needed = max_cuda(configured, self.runtime.required_cuda())
        if needed is None:
            return configured
        if configured is not None and max_cuda(configured) == needed:
            return configured
        return f"{needed:.1f}"

    def compute_cap_min(self) -> Optional[float]:
        """The stricter of compute.gpu.compute_cap_min and the runtime's floor."""
        candidates = [
            c
            for c in (
                self.config.compute.gpu.compute_cap_min,
                self.runtime.required_compute_cap(),
            )
            if c is not None
        ]
        return max(candidates) if candidates else None

    def _ports(self) -> list[int]:
        ports = list(self.runtime.ports())
        ports += list(self.config.service_endpoint_ports())
        if self.config.lifecycle.watchdog.enabled:
            ports.append(self.config.lifecycle.watchdog.port)
        return ports

    def _api_key(self) -> Optional[str]:
        """The key the model server will demand: the configured one, or a fresh one.

        The endpoint is public, and traffic counts as activity: an open one
        would let anyone use the GPU and keep it billing.
        """
        if self.config.runtime.api_key:
            return self.config.runtime.api_key
        if self.runtime.api_key_env is None:
            return None
        return secrets.token_urlsafe(32)

    def _build_onstart(self, token: str, api_key: Optional[str] = None) -> str:
        cfg = self.config
        enabled = cfg.lifecycle.watchdog.enabled
        spec = self.provider.watchdog_spec(None) if enabled else None
        if enabled and spec is None:
            raise UnsupportedCapabilityError(
                f"provider '{self.provider.name}' supplies no watchdog actions; "
                "set lifecycle.watchdog.enabled: false to proceed without remote "
                "lifecycle enforcement"
            )
        agent_source = build_agent_source(spec.actions_source if spec else None)
        # One probe per model endpoint when the machine serves more than one, so
        # the watchdog counts traffic on every server and only idles when all are
        # quiet. probe_specs() on the agent side prefers `probes` and only falls
        # back to the singular `activity_probe` when `probes` is absent — so once
        # `probes` is populated, `activity_probe` is dead weight the agent never
        # reads. That weight is not free: the onstart script rides in a
        # size-capped provider field (Vast: 16 KB), and a second copy of the
        # primary's own probe spec is the kind of margin a services config can't
        # spare. Send one or the other, never both.
        probe = None
        probes = None
        if cfg.lifecycle.traffic_counts_as_activity:
            if self.config.has_services:
                probes = []
                for sm in self.config.served_models():
                    rt = self.runtime if sm.is_primary else runtime_registry.get(sm.config)
                    endpoint_probe = rt.activity_probe()
                    if endpoint_probe:
                        probes.append({**endpoint_probe, "name": sm.name})
            else:
                probe = self.runtime.activity_probe()
        agent_config = build_agent_config(
            provider=self.provider.name,
            instance_id="",  # resolved by /identify or the provider's own env
            token=token,
            port=cfg.lifecycle.watchdog.port,
            interval_s=cfg.watchdog_interval_s,
            # The watchdog starts with the container, but the CLI's waits span
            # the whole boot: never let the remote guard cut a legitimate one.
            startup_grace_s=cfg.boot_timeout_s + cfg.startup_timeout_s + 300.0,
            policy=self.policy_config(),
            # Whole seconds: created_at only ever feeds age/uptime math measured
            # in whole-second policy fields (idle_timeout_s, max_lifetime_s), so
            # the sub-second digits are pure noise here — six-decimal noise that
            # doesn't compress, in a script a provider size-caps (Vast: 16 KB).
            created_at=round(utc_now()),
            watchdog_spec=spec,
            activity_probe=probe,
            probes=probes,
            runtime_pid_path=self.runtime.runtime_pid_path(),
            runtime_log_path=self.runtime.runtime_log_path(),
            # Each secondary's log, named by endpoint, so `/logs <name>` can serve
            # it; the primary stays `logs["runtime"]` above.
            extra_logs={
                sm.name: self._endpoint_runtime_paths(sm.name)[1]
                for sm in self.config.served_models()
                if not sm.is_primary
            },
            stop_keeps_disk=self.provider.capabilities.stop
            and self.provider.capabilities.persistent_disk,
        )
        runtime_env = dict(self.runtime.env())
        # A configured key is already on the command line; only a generated
        # one travels through the environment.
        if api_key and api_key != cfg.runtime.api_key and self.runtime.api_key_env:
            runtime_env[self.runtime.api_key_env] = api_key
        return build_onstart_script(
            agent_source=agent_source,
            agent_config=agent_config,
            runtime_start_command=self.runtime.start_command(),
            runtime_env=runtime_env,
            watchdog_enabled=enabled,
        )

    def _check_budget(self, spec: ComputeSpec, allow_override: bool) -> Optional[float]:
        ceiling = self.config.budget.max_hourly_cost_usd
        if not self.provider.capabilities.pricing_query:
            if ceiling and not allow_override:
                self.echo(
                    "! provider cannot query pricing; budget.max_hourly_cost_usd "
                    "cannot be enforced before provisioning"
                )
            return None
        offers = self.provider.find_offers(spec, limit=5)
        self._cheapest = offers[0] if offers else None
        if not offers:
            return None
        cheapest = offers[0]
        if ceiling and cheapest.hourly_cost_usd > float(ceiling):
            if not allow_override:
                self.events.emit(
                    ev.BUDGET_REJECTED,
                    cheapest_hourly_cost_usd=cheapest.hourly_cost_usd,
                    max_hourly_cost_usd=float(ceiling),
                )
                raise BudgetExceededError(
                    f"cheapest matching offer is ${cheapest.hourly_cost_usd:.3f}/h, above "
                    f"budget.max_hourly_cost_usd (${float(ceiling):.3f}/h). "
                    "Re-run with --allow-cost-override to proceed anyway."
                )
            self.echo(
                f"! cost override: ${cheapest.hourly_cost_usd:.3f}/h exceeds the "
                f"${float(ceiling):.3f}/h budget"
            )
        return cheapest.hourly_cost_usd

    # -- quotes: the offer the user said yes to is the one rented -------------

    def _offers_path(self) -> Path:
        return self.store.dir / "offers.json"

    def offers(self, limit: int = 10, for_minutes_on_4090: Optional[float] = None) -> list[dict[str, Any]]:
        """Matching offers, remembered so `setup --offer` can pin one.

        Cheapest per hour first; with ``for_minutes_on_4090`` (how long the job
        takes on an RTX 4090), cheapest per job first, since a faster card at a
        higher hourly price often costs the same and finishes far sooner.
        """
        from ..providers.gpus import relative_speed

        self.provider.require_capability("pricing_query")
        spec = self.build_spec()
        searched = limit * 5 if for_minutes_on_4090 else limit
        rows = [
            {
                "id": o.id,
                "gpu": o.gpu_name,
                "count": o.gpu_count,
                "vram_gb": o.gpu_vram_gb,
                "disk_gb": o.disk_gb,
                "hourly_cost_usd": o.hourly_cost_usd,
                "region": o.region,
                "cuda_max": o.cuda_max,
            }
            for o in self.provider.find_offers(spec, limit=searched)
        ]
        if for_minutes_on_4090:
            for row in rows:
                speed = relative_speed(row["gpu"])
                minutes = for_minutes_on_4090 / speed if speed else None
                row["est_minutes"] = round(minutes, 1) if minutes else None
                row["est_job_cost_usd"] = (
                    round(row["hourly_cost_usd"] * minutes / 60.0, 4) if minutes else None
                )
            rows.sort(
                key=lambda r: (
                    r["est_job_cost_usd"] is None,
                    r["est_job_cost_usd"] or 0.0,
                    r["est_minutes"] or 0.0,
                )
            )
            rows = rows[:limit]
        try:
            path = self._offers_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"quoted_at": utc_now(), "offers": rows}, indent=2) + "\n")
        except OSError:
            pass  # a read-only project still gets its prices
        return rows

    def _quote_for(self, offer_id: str) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        try:
            rows = json.loads(self._offers_path().read_text()).get("offers") or []
        except (OSError, ValueError):
            rows = []
        for row in rows:
            if str(row.get("id")) == str(offer_id):
                return {"offer_id": str(offer_id), "gpu": row["gpu"], "hourly_cost_usd": row["hourly_cost_usd"]}
        if self.provider.capabilities.pricing_query:
            for offer in self.provider.find_offers(self.build_spec(), limit=50):
                if str(offer.id) == str(offer_id):
                    return {"offer_id": offer.id, "gpu": offer.gpu_name, "hourly_cost_usd": offer.hourly_cost_usd}
        raise ConfigError(
            f"offer {offer_id} is not one `gpu offers` showed for this project; run `gpu offers` "
            "again and ask the user about the card and price it shows"
        )

    @staticmethod
    def _price_tolerance(price: float) -> float:
        # Quotes are compared after rounding; anything beyond that is a new price.
        return max(price * 0.02, 0.001)

    def _pin(self, spec: ComputeSpec, quote: dict[str, Any]) -> None:
        spec.gpu.name_filter = quote["gpu"]
        cap = float(quote["hourly_cost_usd"]) + self._price_tolerance(float(quote["hourly_cost_usd"]))
        spec.max_hourly_cost_usd = min(cap, spec.max_hourly_cost_usd or cap)
        spec.preferred_offer_id = quote["offer_id"]

    def rented_vs_quoted(self, state: RuntimeState) -> dict[str, Any]:
        """What was rented next to what the user was quoted, and whether they agree."""
        instance = state.instance
        rented = {
            "instance_id": state.instance_id,
            "gpu": instance.gpu_name if instance else None,
            "hourly_cost_usd": instance.hourly_cost_usd if instance else state.hourly_cost_usd,
        }
        quote = self.quote
        out: dict[str, Any] = {"rented": rented, "quoted": quote, "matches_quote": True}
        if not quote or not rented["gpu"]:
            return out
        price = rented["hourly_cost_usd"] or 0.0
        same_card = quote["gpu"].lower() in rented["gpu"].lower()
        dearer = price > float(quote["hourly_cost_usd"]) + self._price_tolerance(float(quote["hourly_cost_usd"]))
        if same_card and not dearer:
            return out
        out["matches_quote"] = False
        out["warning"] = (
            f"rented {rented['gpu']} at ${price:.3f}/h, not the {quote['gpu']} at "
            f"${float(quote['hourly_cost_usd']):.3f}/h that was quoted: tell the user before using it"
            + ("; a higher price needs their yes" if dearer else "")
        )
        return out

    def _refuse_no_wait_for_client_deploy(self, wait: bool) -> None:
        if not wait and (self.runtime.service or self.config.has_services):
            raise ConfigError(
                "--no-wait cannot background this runtime: its server is deployed during "
                "setup, not by a launcher on the machine. Run `gpu setup` (it waits through "
                "the boot) for an hf/custom model or any configured service."
            )

    def _warn_unbounded_hybrid_seqs(self) -> None:
        """Best-effort pre-rent guard: warn when serving a hybrid model with no
        max_num_seqs set (the documented Mamba-cache OOM). Any failure to inspect
        the model is swallowed — this must never block a legitimate setup."""
        cfg = self.config
        if cfg.runtime.engine != "vllm" or cfg.runtime.max_num_seqs is not None:
            return
        # The Mamba-cache OOM is a long-context problem: at a modest context even
        # the default max_num_seqs usually fits. Skip the inspection (an HF round
        # trip on the rent hot path) below a long-context threshold.
        if (cfg.runtime.context_length or 0) < 32768:
            return
        try:
            from .credentials import CredentialResolver
            from .model_inspect import hybrid_seqs_warning, inspect_model

            token = CredentialResolver(cfg.project_dir).get("HF_TOKEN")
            insp = inspect_model(cfg.model.id, token=token)
            warning = hybrid_seqs_warning(
                getattr(insp, "is_hybrid_attention", False),
                cfg.runtime.max_num_seqs,
                cfg.runtime.context_length,
            )
        except Exception:  # noqa: BLE001 - a sizing hint must never break setup
            return
        if warning:
            self.echo(f"! {warning}")

    def setup(
        self,
        *,
        recreate: bool = False,
        allow_cost_override: bool = False,
        wait: bool = True,
        offer_id: Optional[str] = None,
    ) -> RuntimeState:
        cfg = self.config
        fingerprint = cfg.fingerprint()
        pinned = self._quote_for(offer_id) if offer_id else None
        self.quote = pinned

        with self.store.process_lock():
            state = self._reconcile(self.store.load())
            # A new setup attempt supersedes any earlier failure, so a later
            # `gpu eta` does not report a stale one (even if this attempt is
            # refused before provisioning, e.g. over budget). Persist the clear
            # now, before any such early raise, or it is lost.
            if state.last_setup_error is not None:
                state.last_setup_error = None
                self.store.save(state)

            # -- idempotency (spec section 23) -----------------------------
            if state.has_instance():
                if state.fingerprint != fingerprint and not recreate:
                    raise ConfigError(
                        f"instance {state.instance_id} was provisioned for a different "
                        "runtime (gpu.yaml changed since setup). Re-run with "
                        "`--recreate` to replace it, or `gpu destroy` first."
                    )
                if not recreate:
                    self.echo(f"= reusing instance {state.instance_id} ({state.state})")
                    self.store.save(state)
                    if wait:
                        # ensure_ready reconciles the watchdog policy itself.
                        return self.ensure_ready(state=state)
                    # No wait: still push an edited policy to a machine that is
                    # already up, so --no-wait does not silently keep the old cap.
                    self._report_policy_sync(self.sync_watchdog_policy(state))
                    return state
                # A client-deployed runtime (an hf/custom primary, or any
                # secondary service) has its server pushed to the box *during*
                # setup: there is no background launcher to come up on its own,
                # so --no-wait on a fresh machine would leave it idle and
                # billing with nothing to wait for. Refuse *before* destroying
                # the machine being replaced, not after.
                self._refuse_no_wait_for_client_deploy(wait)
                self.echo(f"~ replacing instance {state.instance_id}")
                self._terminate(state, action=policy.ACTION_DESTROY, reason="recreate")

            # Same refusal for a first provision (no instance to replace).
            self._refuse_no_wait_for_client_deploy(wait)

            # A hybrid model with no max_num_seqs can OOM on boot (its Mamba state
            # is sized for vLLM's large default). Say so before we rent, not after.
            self._warn_unbounded_hybrid_seqs()

            # -- provision ------------------------------------------------
            token = watchdog_pkg.generate_token()
            api_key = self._api_key()
            onstart = self._build_onstart(token, api_key)

            self.events.emit(
                ev.PROVISION_REQUESTED,
                model=cfg.model.id,
                engine=cfg.runtime.engine,
                gpu_count=cfg.compute.gpu.count,
                min_vram_gb=cfg.compute.gpu.min_vram_gb,
                fingerprint=fingerprint,
            )
            self.echo(
                f"> searching {self.provider.display_name} for {cfg.compute.gpu.count}x "
                f">={cfg.compute.gpu.min_vram_gb}GB GPU, {cfg.compute.disk_gb}GB disk"
            )

            # On a GPU marketplace a bad host is normal: one that cannot pull
            # the image, or reach the registry at all, costs one attempt and
            # its machine is not rented again by this setup. Retrying means
            # destroying the bad one first, so it needs cleanup_on_setup_failure.
            attempts = cfg.compute.host_attempts if cfg.lifecycle.cleanup_on_setup_failure else 1
            bad_hosts = BadHosts()
            excluded: list[str] = bad_hosts.recent(self.provider.name)
            for attempt in range(1, attempts + 1):
                spec = self.build_spec(onstart)
                spec.exclude_hosts = list(excluded)
                if pinned:
                    self._pin(spec, pinned)
                    if not self.provider.find_offers(spec, limit=1):
                        exc = CapacityUnavailableError(
                            f"the {pinned['gpu']} at ${float(pinned['hourly_cost_usd']):.3f}/h the user approved "
                            "is no longer available at that price. Nothing was rented: run `gpu offers` "
                            "and ask the user again"
                        )
                        self._fail_setup(state, exc)
                        raise exc
                # Every new offer is held to the budget, not just the first.
                estimated = self._check_budget(spec, allow_cost_override)
                if estimated:
                    self.echo(f"  cheapest match: ${estimated:.3f}/h")
                if self.quote is None and self._cheapest is not None:
                    cheapest = self._cheapest
                    self.quote = {
                        "offer_id": cheapest.id,
                        "gpu": cheapest.gpu_name,
                        "hourly_cost_usd": cheapest.hourly_cost_usd,
                    }
                try:
                    return self._provision(state, spec, token, fingerprint, wait, api_key)
                except HostFailure as exc:
                    retry = attempt < attempts
                    self._host_failed(state, exc, attempt, attempts, retry)
                    if retry and self._discard_host(state, exc, excluded, bad_hosts):
                        continue
                    if exc.instance is not None and exc.instance.host_id:
                        # The last host failed as surely as the others: the
                        # next setup must not walk straight back onto it.
                        bad_hosts.mark(self.provider.name, exc.instance.host_id, exc.reason)
                    if retry or attempts == 1:
                        self._fail_setup(state, exc)
                        raise
                    final = HostFailure(
                        f"{attempts} machines in a row failed to boot, giving up "
                        f"(compute.host_attempts). Last: {exc}",
                        reason=exc.reason,
                        instance=exc.instance,
                    )
                    self._fail_setup(state, final)
                    raise final from exc
                except (JambuError, KeyboardInterrupt) as exc:
                    # Ctrl-C included: nobody is left to use the machine this
                    # setup was renting, so it must not stay booting on the bill.
                    self._fail_setup(state, exc)
                    raise
            raise AssertionError("unreachable: the last attempt returns or raises")

    def _provision(
        self,
        state: RuntimeState,
        spec: ComputeSpec,
        token: str,
        fingerprint: str,
        wait: bool,
        api_key: Optional[str] = None,
    ) -> RuntimeState:
        cfg = self.config
        instance = self.provider.setup(spec)
        self.echo(
            f"+ instance {instance.id} created "
            f"({instance.gpu_count or cfg.compute.gpu.count}x "
            f"{instance.gpu_name or 'GPU'}"
            + (
                f", ${instance.hourly_cost_usd:.3f}/h)"
                if instance.hourly_cost_usd
                else ")"
            )
        )

        state.provider = self.provider.name
        state.instance_id = instance.id
        state.instance = instance
        state.fingerprint = fingerprint
        state.provider_account_id = self._safe_account_id()
        state.model_id = cfg.model.id
        state.api_key = api_key
        state.created_at = instance.created_at or utc_now()
        state.last_activity = utc_now()
        state.starting = True
        state.last_setup_error = None  # a fresh boot clears the previous failure
        state.boot_started_at = state.created_at  # a cold boot's clock starts now
        state.boot_kind = "cold"
        state.state = InstanceState.PROVISIONING.value
        state.hourly_cost_usd = instance.hourly_cost_usd
        state.locked = False
        state.locked_until = None
        # Billing starts the moment the provider creates the instance,
        # not at the next reconcile - start the clock now so a long
        # provisioning/startup wait is never undercounted.
        state.billed_seconds = 0.0
        state.running_since = state.created_at
        state.mark_session_start(state.created_at)
        state.watchdog = WatchdogInfo(
            installed=cfg.lifecycle.watchdog.enabled,
            token=token,
            port=cfg.lifecycle.watchdog.port,
            url=instance.endpoint_url("watchdog"),
        )
        # Persist before the long wait: a crash here must still leave a
        # destroyable record (spec criterion 4).
        self.store.save(state)
        self.events.emit(
            ev.INSTANCE_CREATED,
            instance_id=instance.id,
            host_id=instance.host_id,
            gpu_name=instance.gpu_name,
            gpu_count=instance.gpu_count,
            hourly_cost_usd=instance.hourly_cost_usd,
        )

        compared = self.rented_vs_quoted(state)
        if compared.get("warning"):
            self.echo(f"! {compared['warning']}")
        if not wait:
            return state
        return self.ensure_ready(state=state, fresh_boot=True)

    def _host_failed(
        self,
        state: RuntimeState,
        exc: HostFailure,
        attempt: int,
        attempts: int,
        retry: bool,
    ) -> None:
        instance = exc.instance
        host_id = instance.host_id if instance else None
        instance_id = instance.id if instance else state.instance_id
        self.events.emit(
            ev.HOST_FAILED,
            instance_id=instance_id,
            host_id=host_id,
            reason=exc.reason,
            error=str(exc),
            attempt=attempt,
            host_attempts=attempts,
        )
        line = f"! host {host_id or instance_id} failed ({exc.reason})"
        if retry:
            line += f"; trying another machine ({attempt + 1}/{attempts})"
        self.echo(line)

    def _discard_host(
        self,
        state: RuntimeState,
        exc: HostFailure,
        excluded: list[str],
        bad_hosts: Optional["BadHosts"] = None,
    ) -> bool:
        """Destroy a machine that failed to boot so another can be rented.

        False when it could not be destroyed: renting another would leave two
        instances billing, so setup stops there.
        """
        instance = exc.instance
        try:
            if state.instance_id:
                self._terminate(state, action=policy.ACTION_DESTROY, reason="host_failure")
            elif instance is not None:
                # Vanished: already out of the state. Destroying is idempotent
                # and makes sure it is really gone before renting another.
                self.provider.destroy(instance)
        except JambuError as cleanup_exc:
            self.echo(f"! could not destroy the failed instance: {cleanup_exc}")
            return False
        self.store.save(state)
        host_id = instance.host_id if instance else None
        if host_id:
            excluded.append(host_id)
            if bad_hosts is not None:
                bad_hosts.mark(self.provider.name, host_id, exc.reason)
        return True

    def _runtime_tail(self, state: RuntimeState, limit: int) -> list[str]:
        """The model server's last log lines from the watchdog, or [] (never raises)."""
        return self._endpoint_tail(state, "runtime", limit)

    def _endpoint_tail(self, state: RuntimeState, name: str, limit: int) -> list[str]:
        """The last log lines of one endpoint's server (`runtime` = primary), or
        [] (never raises). A secondary's log is served by name once published."""
        try:
            client = self.beacon(state)
            return list(client.logs(name, limit)) if client is not None else []
        except Exception:  # noqa: BLE001 - best effort, for progress and post-mortems
            return []

    def _failure_sections(self, state: RuntimeState, limit: int) -> list[tuple[str, list[str]]]:
        """Every served endpoint's log tail, primary first, empty ones dropped.
        With services this is more than the primary, so a failed secondary's own
        log is saved, not just the primary's (which may have come up fine)."""
        sections: list[tuple[str, list[str]]] = []
        primary = self._endpoint_tail(state, "runtime", limit)
        if primary:
            sections.append(("model (primary)", primary))
        for sm in self.config.served_models():
            if sm.is_primary:
                continue
            tail = self._endpoint_tail(state, sm.name, limit)
            if tail:
                sections.append((f"{sm.name} (service)", tail))
        return sections

    def _keep_failure_log(self, state: RuntimeState) -> None:
        """Save every server's log before the machine (and the logs) is destroyed."""
        sections = self._failure_sections(state, 300)
        if not sections:
            return
        path = Path(self.store.logs_dir) / f"setup-failure-{state.instance_id}.log"
        body = "\n\n".join(
            f"===== {label} =====\n" + "\n".join(lines) for label, lines in sections
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body + "\n")
        except OSError:
            path = None
        # Echo the last section: with services the failing secondary is appended
        # after the primary, so this shows the log that actually matters.
        label, tail = sections[-1]
        self.echo(f"! the model server's last lines [{label}]:")
        for line in tail[-15:]:
            self.echo(f"    {line[:200]}")
        if path is not None:
            self.echo(f"  full log: {path}")

    def _fail_setup(self, state: RuntimeState, exc: BaseException) -> None:
        cfg = self.config
        # Keep the reason on the state: cleanup below may destroy the instance,
        # and without this `gpu eta` would see "no machine" and no cause.
        state.last_setup_error = str(exc)
        self.events.emit(ev.SETUP_FAILED, error=str(exc), error_type=type(exc).__name__)
        if state.instance_id:
            self._keep_failure_log(state)
        if cfg.lifecycle.cleanup_on_setup_failure and state.instance_id:
            self.echo(f"! setup failed, cleaning up instance {state.instance_id}")
            try:
                self._terminate(state, action=policy.ACTION_DESTROY, reason="setup_failure")
                self.events.emit(ev.CLEANUP_PERFORMED, instance_id=state.instance_id)
            except JambuError as cleanup_exc:
                self.events.emit(
                    ev.PROVIDER_ERROR, operation="cleanup", error=str(cleanup_exc)
                )
                self.echo(f"! cleanup failed: {cleanup_exc}")
        self.store.save(state)

    # ------------------------------------------------------------------
    # readiness
    # ------------------------------------------------------------------

    def ensure_ready(
        self, state: Optional[RuntimeState] = None, fresh_boot: bool = False
    ) -> RuntimeState:
        """Guarantee the configured runtime is available (spec section 16).

        ``fresh_boot`` is set by `_provision` for a just-created machine; a
        restart-from-stopped is detected here. Either one is a real boot whose
        duration feeds the `gpu eta` history; a no-op reuse of an already-serving
        machine is not.
        """
        with self.store.process_lock():
            did_boot = fresh_boot
            state = state if state is not None else self._reconcile(self.store.load())

            if not state.has_instance():
                self.store.save(state)
                return self.setup()

            instance = state.instance
            if instance is None:
                raise StateError("state has an instance id but no instance record")

            if state.state == InstanceState.STOPPED.value:
                did_boot = True
                if not self.provider.capabilities.stop:
                    raise UnsupportedCapabilityError(
                        f"provider '{self.provider.name}' cannot restart instances"
                    )
                self.echo(f"> starting instance {instance.id}")
                parked = bool(self.config.lifecycle.park)
                # Clear the old endpoint and mark STARTING *before* the provider
                # call, and persist it: from this moment a concurrent `gpu eta`
                # must not see the stale stopped state or probe the dead address.
                state.starting = True
                state.state = InstanceState.STARTING.value
                state.endpoint = None
                state.boot_started_at = time.time()  # a restart's boot clock starts now
                state.boot_kind = "restart"
                self.store.save(state)
                try:
                    instance = self.provider.start(instance)
                    state.instance = instance
                    state.mark_billable(True)  # billing resumes now, not at the next reconcile
                    state.mark_session_start()  # max_lifetime and budget restart with it
                    self.store.save(state)
                    self.events.emit(ev.INSTANCE_STARTED, instance_id=instance.id)
                    if parked:
                        instance = self._wait_running(state, timeout=PARK_RESTART_S)
                except (HostFailure, ProviderError) as exc:
                    if not parked:
                        # Undo the pre-start STARTING mark, or the saved state
                        # keeps `starting` and suppresses the local idle rule
                        # until the next successful ensure_ready.
                        state.starting = False
                        state.state = InstanceState.STOPPED.value
                        state.boot_started_at = None
                        state.boot_kind = None
                        self.store.save(state)
                        raise
                    return self._unpark_cold(state, exc)

            instance = self._wait_running(state)
            state.instance = instance
            state.endpoint = instance.endpoint_url(ENDPOINT_NAME)
            watchdog_url = instance.endpoint_url("watchdog")
            if watchdog_url:
                state.watchdog.url = watchdog_url
            self.store.save(state)

            self._connect_watchdog(state)
            # Reconcile gpu.yaml policy onto the (now reachable) watchdog before
            # the long runtime wait, so a machine that is reused, restarted from
            # stopped, or brought up for a run/job/pool enforces the current cap
            # and timeouts rather than the ones it booted with.
            self._report_policy_sync(self.sync_watchdog_policy(state))
            self._start_fetch(state)

            if self.runtime.service or self.config.has_services:
                self._deploy_service(state)
            if self.config.runtime.engine != "none":
                self._wait_runtime(state)
            else:
                # No primary server to wait for; still wait any secondary
                # services, then end the watchdog's startup grace (an unused
                # bare machine would otherwise bill until the grace expires).
                if self.config.has_services:
                    self._wait_secondary_endpoints(state)
                client = self.beacon(state)
                if client is not None:
                    client.mark_ready()

            state.starting = False
            state.state = InstanceState.READY.value
            state.last_setup_error = None
            # Record the boot this call actually waited through (cold or restart),
            # timed from when it began, then clear the in-progress markers. A
            # no-op reuse never set them, so it records nothing.
            if state.boot_started_at is not None:
                if did_boot:
                    self._record_boot(
                        state, time.time() - state.boot_started_at, state.boot_kind or "cold"
                    )
                state.boot_started_at = None
                state.boot_kind = None
            state.touch()
            self.store.save(state)
            self._pull_watchdog_events(state)
            return state

    def _pull_watchdog_events(self, state: RuntimeState) -> None:
        """Bring the watchdog's events home now: if the machine goes while nobody
        runs gpu, they are the only record that it was guarded."""
        client = self.beacon(state)
        if client is None:
            return
        try:
            pulled = client.events(limit=200)
        except Exception:  # noqa: BLE001 - a record, never a failure
            return
        if pulled:
            self.events.extend(pulled)

    def _unpark_cold(self, state: RuntimeState, exc: Exception) -> RuntimeState:
        """A parked machine that does not come back (on Vast, someone else may
        have rented its GPU) is destroyed and replaced by a cold setup."""
        instance_id = state.instance_id
        self.echo(
            f"! parked instance {instance_id} did not restart within "
            f"{format_duration(PARK_RESTART_S)} ({exc}); renting a new machine"
        )
        self.events.emit(ev.PARK_RESTART_FAILED, instance_id=instance_id, error=str(exc)[:300])
        self._terminate(state, action=policy.ACTION_DESTROY, reason="park_restart_failed")
        self.store.save(state)
        return self.setup()

    def _wait_running(self, state: RuntimeState, timeout: Optional[float] = None) -> Instance:
        """Wait for the machine itself (mostly the image pull), up to
        health.boot_timeout. The container has not run yet, so every failure
        here is the host's.
        """
        instance = state.instance
        assert instance is not None
        boot_timeout = timeout or self.config.boot_timeout_s
        stall_timeout = (
            self.config.pull_stall_timeout_s if self.provider.capabilities.boot_progress else None
        )
        deadline = time.time() + boot_timeout
        announced = False
        # Live, healthy pulls printed a new line every 1-8 minutes; stalled ones
        # froze (or retried one layer) until boot_timeout, 30 minutes per host.
        progress: Optional[str] = None
        progress_at = time.time()
        while time.time() < deadline:
            status = self.provider.status(instance)
            if not status.exists:
                state.clear_instance()
                self.store.save(state)
                raise HostFailure(
                    f"instance {instance.id} vanished at the provider while starting",
                    reason="vanished while booting",
                    instance=instance,
                )
            current = status.instance or instance
            if status.state is InstanceState.FAILED:
                detail = (status.message or "").strip() or "no detail"
                raise HostFailure(
                    f"instance {instance.id} failed: {detail}",
                    reason=detail.splitlines()[0][:160],
                    instance=current,
                )
            ready_ports = self._ports()
            have_ports = all(
                current.endpoints.get(name) is not None
                for name in self._endpoint_names()
            )
            if status.state in (
                InstanceState.READY,
                InstanceState.BUSY,
                InstanceState.IDLE,
            ) and (have_ports or not ready_ports):
                return current
            moved = _pull_progress(status.message)
            if moved is not None and moved != progress:
                progress, progress_at = moved, time.time()
            elif stall_timeout and time.time() - progress_at >= stall_timeout:
                last = (status.message or "").strip().splitlines()
                raise HostFailure(
                    f"instance {instance.id}'s image pull made no progress for "
                    f"{format_duration(stall_timeout)} (health.pull_stall_timeout)"
                    + (f"; last: {last[-1][:160]}" if last else ""),
                    reason=f"image pull stalled for {format_duration(stall_timeout)}",
                    instance=current,
                )
            if not announced:
                announced = True
                self.echo("  waiting for the machine to come up ...")
            time.sleep(6)
        raise HostFailure(
            f"instance {instance.id} was not running after "
            f"{format_duration(boot_timeout)} (health.boot_timeout)",
            reason=f"image pull timed out after {format_duration(boot_timeout)}",
            instance=instance,
        )

    def _endpoint_names(self) -> list[str]:
        names = []
        if self.config.runtime.engine != "none":
            names.append(ENDPOINT_NAME)
        if self.config.lifecycle.watchdog.enabled:
            names.append("watchdog")
        return names

    def _connect_watchdog(self, state: RuntimeState) -> None:
        if not self.config.lifecycle.watchdog.enabled:
            return
        client = self.beacon(state)
        if client is None:
            state.watchdog.last_error = "no watchdog endpoint published"
            self.echo("! watchdog port was not published; lifecycle guard is local-only")
            return

        deadline = time.time() + 90
        while time.time() < deadline:
            if client.ping():
                client.identify(state.instance_id or "", state.hourly_cost_usd)
                client.mark_starting()
                state.watchdog.installed = True
                state.watchdog.last_contact = utc_now()
                state.watchdog.last_error = None
                self.echo(f"+ lifecycle watchdog live at {state.watchdog.url}")
                self.store.save(state)
                return
            time.sleep(5)

        state.watchdog.last_error = "did not answer within 90s"
        self.echo(
            "! the remote watchdog never answered. The instance is NOT protected "
            "by an independent guard - check `gpu logs`, and run "
            "`gpu destroy` if this is unexpected."
        )

    def sync_watchdog_policy(self, state: RuntimeState) -> dict:
        """Reconcile gpu.yaml lifecycle/budget policy onto the live watchdog.

        The watchdog enforces the cap, the idle timeout and the lifetime on its
        own; editing gpu.yaml while a machine runs otherwise leaves the machine
        on the old values (the budget is not part of the instance fingerprint,
        so reuse does not recreate). This diffs the policy computed from the
        current config against what the watchdog actually holds and pushes only
        the differences over the authenticated /identify route, recording the
        change for audit. Best-effort: an unreachable watchdog is a no-op.
        """
        result: dict = {"changed": {}, "reachable": False, "reason": "disabled", "decision": None}
        if not self.config.lifecycle.watchdog.enabled:
            return result
        client = self.beacon(state)
        if client is None:
            result["reason"] = "no_watchdog_endpoint"
            return result
        remote = client.try_state()
        if not isinstance(remote, dict):
            result["reason"] = "unreachable"
            return result
        result["reachable"] = True
        local = self.policy_config(state.hourly_cost_usd).to_dict()
        changed = policy.diff_policy(local, remote.get("policy") or {})
        if not changed:
            result["reason"] = "in_sync"
            return result
        pushed = client.identify(
            state.instance_id or "",
            state.hourly_cost_usd,
            policy={field: change["new"] for field, change in changed.items()},
        )
        if pushed is None:  # lost the watchdog between the read and the write
            result["reachable"] = False
            result["reason"] = "unreachable"
            return result
        result["changed"] = changed
        result["reason"] = "synced"
        self.events.emit(ev.POLICY_SYNCED, changes=changed)
        # Re-read so the caller can warn when the new policy makes the guard
        # stop or destroy the machine on its next tick (a tightened cap/timeout).
        after = client.try_state()
        if isinstance(after, dict):
            result["decision"] = after.get("decision")
        return result

    def _report_policy_sync(self, result: dict) -> None:
        for field, change in (result.get("changed") or {}).items():
            self.echo(f"~ watchdog policy: {field} {change['old']} -> {change['new']}")
        decision = result.get("decision") or {}
        if decision.get("action") in (policy.ACTION_STOP, policy.ACTION_DESTROY):
            self.echo(
                f"! this change makes the watchdog {decision['action']} the machine now "
                f"({decision.get('reason')})"
            )

    def policy_sync(self) -> dict:
        """Reconcile the live watchdog's lifecycle/budget policy with gpu.yaml.

        The explicit form of what a reused `gpu setup` now does, for when the
        user edited a cap or timeout and does not want to re-run setup.
        """
        with self.store.process_lock():
            state = self._reconcile(self.store.load())
            self.store.save(state)
            if not state.has_instance():
                return {
                    "changed": {},
                    "reachable": False,
                    "reason": "no_instance",
                    "decision": None,
                    "instance_id": None,
                }
            result = self.sync_watchdog_policy(state)
            result["instance_id"] = state.instance_id
            return result

    def _boot_history(self) -> boot.BootHistory:
        return boot.BootHistory(self.store.dir)

    def _record_boot(self, state: RuntimeState, seconds: float, kind: str) -> None:
        """Remember how long this boot took, to calibrate the next ETA.

        ``seconds`` is measured across this ensure_ready call, not from
        ``created_at``, so a reuse or a long-stopped machine cannot contribute a
        bogus multi-hour figure. An implausible value (beyond the configured
        boot + startup budget) is dropped rather than poisoning the median.
        """
        cap = self.config.boot_timeout_s + self.config.startup_timeout_s + 300.0
        if seconds <= 0 or seconds > cap:
            return
        gpu = state.instance.gpu_name if state.instance else ""
        self._boot_history().record(seconds, gpu=gpu or "", model=self.config.model.id, kind=kind)

    def eta(self) -> dict[str, Any]:
        """Boot progress without blocking: the current phase, whether the
        machine is ready or has failed, and an estimate of the time left
        calibrated by this project's past boots. One round of observations, no
        waiting - safe to poll (that is what `gpu wait` does). Like `gpu status`
        it tolerates a setup holding the process lock: it then reads the last
        saved state and still asks the watchdog, which needs no lock."""
        state, busy = self._observe()

        inst = InstanceState(state.state) if state.instance_id else None
        running = {
            InstanceState.STARTING,
            InstanceState.READY,
            InstanceState.BUSY,
            InstanceState.IDLE,
        }
        engine_none = self.config.runtime.engine == "none"

        stopped = inst in (InstanceState.STOPPED, InstanceState.DESTROYED) if inst else False

        client = self.beacon(state)
        remote = client.try_state() if client is not None else None
        remote = remote if isinstance(remote, dict) else None
        watchdog_reachable = remote is not None
        runtime_exited = bool(remote) and remote.get("runtime_alive") is False

        # Readiness is the model answering its health URL, not the launcher
        # process being alive (that is true the whole time weights download).
        # One short probe; skip it for a bare engine:none machine (nothing to
        # probe) and for any machine the saved state calls stopped - its old
        # endpoint may now answer for someone else, and a restart always clears
        # the endpoint before it reuses the state, so there is nothing to probe.
        healthy = None
        if not engine_none and state.endpoint and not stopped:
            ok, _detail = health_probe(
                self.runtime.health_url(state.endpoint), timeout=HEALTH_PROBE_S
            )
            healthy = ok

        fetching = False
        if watchdog_reachable and healthy is not True and client is not None:
            fs = client.fetch_status()
            fetching = isinstance(fs, dict) and fs.get("state") in ("planning", "fetching")

        phase, ready, failed = boot.boot_phase(
            has_instance=state.has_instance(),
            setup_active=busy,
            provider_terminal_failed=inst == InstanceState.FAILED,
            provider_terminal_stopped=stopped,
            provider_running=inst in running if inst else False,
            watchdog_reachable=watchdog_reachable,
            healthy=healthy,
            saved_ready=state.state
            in (InstanceState.READY.value, InstanceState.IDLE.value, InstanceState.BUSY.value)
            and not state.starting
            # The watchdog clears `starting` once the *primary* answers, even if
            # a secondary service never came up. boot_started_at stays set until
            # ensure_ready finishes for real, so it is the honest "boot done"
            # signal here - but only for services, since a bare --no-wait machine
            # never runs ensure_ready and would otherwise never read ready.
            and not (self.config.has_services and state.boot_started_at is not None),
            has_services=self.config.has_services,
            fetching=fetching,
            runtime_exited=runtime_exited,
            engine_none=engine_none,
        )

        # A setup that failed definitively (its reason is on the state) is a
        # failure, whether the instance was cleaned up or kept - unless a setup
        # is running now (the failure may be from a prior attempt) or the machine
        # has since come healthy.
        if state.last_setup_error and not busy and not ready and phase != "failed":
            phase, ready, failed = "failed", False, True

        on_ladder = phase in boot.PHASES and not ready
        overdue = False
        next_hint = _ETA_NEXT.get(phase)
        if on_ladder:
            start = state.boot_started_at or state.running_since or state.created_at
            elapsed = max(0.0, time.time() - start) if start else 0.0
            kind = state.boot_kind
            default = DEFAULT_RESTART_ESTIMATE_S if kind == "restart" else DEFAULT_BOOT_ESTIMATE_S
            estimate = self._boot_history().estimate(model=self.config.model.id, kind=kind) or default
            eta_s = max(0.0, estimate - elapsed)
            progress = round(min(0.99, elapsed / estimate), 2) if estimate else 0.0
            # Past the estimate the ETA is spent; say so rather than sit at
            # "99%, 0s left" forever, and past ~2x point at the way out.
            overdue = bool(estimate and elapsed > estimate)
            if estimate and elapsed > STALLED_FACTOR * estimate:
                next_hint = _ETA_STALLED_NEXT
        else:
            # Ready, failed, stopped or none: a boot clock and an ETA are
            # meaningless, and a stale created_at age must not show as "elapsed".
            elapsed = estimate = eta_s = None
            progress = 1.0 if ready else 0.0

        # A machine that failed setup with its instance kept (cleanup off) can
        # come up on its own later. Once it reads ready, drop the stale failure
        # reason so a single later probe miss does not flip eta back to failed.
        if ready and not busy and state.last_setup_error is not None:
            try:
                with self.store.process_lock(timeout=READ_LOCK_WAIT_S):
                    fresh = self.store.load()
                    fresh.last_setup_error = None
                    self.store.save(fresh)
            except LockBusy:
                pass

        reason = None
        if failed:
            reason = (
                self._runtime_exited(state)
                or state.last_setup_error
                or state.watchdog.last_error
                or "the boot failed"
            )

        # When useful work holds a ready machine (a keepalive lease, a running
        # job, a `gpu run`), say so where the idle countdown would otherwise
        # go: the next thing that happens is the work finishing, not a shutdown.
        held_workloads = 0
        if ready:
            snap = self.snapshot(state)
            held_workloads = len(snap.pending(self.policy_config(state.hourly_cost_usd)))
            if held_workloads:
                next_hint = (
                    f"held by {held_workloads} active workload(s); "
                    "idle shutdown is deferred until they finish"
                )

        return {
            "instance_id": state.instance_id,
            "state": state.state if state.instance_id else "none",
            "phase": phase,
            "phases": list(boot.PHASES),
            "phase_index": boot.PHASES.index(phase) if phase in boot.PHASES else None,
            "ready": ready,
            "failed": failed,
            "reason": reason,
            "next": next_hint,
            "overdue": overdue,
            "elapsed_s": None if elapsed is None else round(elapsed, 1),
            "estimated_total_s": None if estimate is None else round(estimate, 1),
            "eta_s": None if eta_s is None else round(eta_s, 1),
            "progress": progress,
            "held_workloads": held_workloads,
        }

    def _start_fetch(self, state: RuntimeState) -> None:
        """Have the watchdog fetch the weights; the launcher waits for them."""
        self._fetching = False
        request = self.runtime.fetch_request()
        client = self.beacon(state)
        if request is None or client is None:
            return
        loaded = client.ensure_extension(FETCH_EXTENSION_NAME, FETCH_EXTENSION_PATH.read_text())
        status = client.fetch_start(request) if loaded else None
        if not isinstance(status, dict):
            self.echo(
                "! the weight fetcher did not start; the model server downloads the "
                "weights itself (after waiting up to 2 minutes for the fetcher)"
            )
            return
        self._fetching = True
        self.events.emit(ev.WEIGHTS_FETCH_STARTED, state=status.get("state"), repo=request["repo"])

    def _await_fetch(self, state: RuntimeState) -> None:
        """Wait out the watchdog's weight fetch; replace a host that is too slow.

        The startup timeout starts after this: a download that keeps above
        health.fetch_min_mbps is never cut off by it.
        """
        client = self.beacon(state)
        if client is None or not self._fetching:
            return
        floor = float(self.config.health.fetch_min_mbps or 0)
        slow_after = self.config.fetch_slow_timeout_s
        fetching_since: Optional[float] = None
        unreachable_since: Optional[float] = None
        last_echo = last_check = time.time()
        while True:
            status = client.fetch_status()
            now = time.time()
            if status is None:
                unreachable_since = unreachable_since or now
                if now - unreachable_since > 120:
                    self.echo("! the watchdog stopped answering during the weight fetch")
                    return
            else:
                unreachable_since = None
                phase = status.get("state")
                if phase not in ("planning", "fetching"):
                    self._fetch_ended(status)
                    return
                if phase == "fetching":
                    fetching_since = fetching_since or now
                    rate = float(status.get("rate_mbps") or 0.0)
                    if now - last_echo >= 15:
                        last_echo = now
                        self.echo(
                            f"  fetching weights: {status.get('bytes_done', 0) / 1e9:.1f} of "
                            f"{(status.get('bytes_total') or 0) / 1e9:.1f} GB at "
                            f"{rate / 8:.0f} MB/s"
                        )
                    if slow_after and floor and now - fetching_since >= slow_after and rate < floor:
                        raise HostFailure(
                            f"the weights arrived at {rate:.0f} Mbps over the last "
                            f"{format_duration(slow_after)}, under health.fetch_min_mbps "
                            f"({floor:.0f})",
                            reason="weights download too slow on this host",
                            instance=state.instance,
                        )
            if now - last_check >= PROVIDER_CHECK_S:
                last_check = now
                gone = self._instance_gone(state)
                if gone:
                    raise RuntimeStartupError(f"model server did not start: {gone}")
            time.sleep(2.0)

    def _fetch_ended(self, status: dict) -> None:
        phase = status.get("state")
        fields = {k: status.get(k) for k in ("bytes_total", "seconds", "reason", "error")}
        if phase == "done" and status.get("seconds"):
            fields["mb_per_s"] = round(
                (status.get("bytes_total") or 0) / 1e6 / max(float(status["seconds"]), 0.001), 1
            )
            self.echo(
                f"+ weights fetched: {(status.get('bytes_total') or 0) / 1e9:.1f} GB in "
                f"{float(status['seconds']):.0f}s ({fields['mb_per_s']:.0f} MB/s)"
            )
        elif phase in ("failed", "skipped"):
            self.echo(
                f"  weight fetch {phase} ({status.get('error') or status.get('reason')}); "
                "the model server downloads them itself"
            )
        self.events.emit(ev.WEIGHTS_FETCH_ENDED, state=phase, **{k: v for k, v in fields.items() if v is not None})

    def _instance_gone(self, state: RuntimeState) -> Optional[str]:
        instance = state.instance
        if instance is None:
            return None
        try:
            status = self.provider.status(instance)
        except ProviderError:
            return None
        if not status.exists:
            return "the instance disappeared at the provider"
        if status.state is InstanceState.FAILED:
            return status.message or "the instance entered a failed state"
        if status.state is InstanceState.STOPPED:
            return "the instance was stopped"
        return None

    def _wait_runtime(self, state: RuntimeState) -> None:
        endpoint = state.endpoint
        if not endpoint:
            raise RuntimeStartupError(
                "the model port was never published by the provider; cannot reach the runtime"
            )
        url = self.runtime.health_url(endpoint)
        self.events.emit(
            ev.RUNTIME_STARTING, endpoint=endpoint, engine=self.config.runtime.engine
        )
        self.echo(f"> waiting for {self.runtime.describe()} at {endpoint}")
        started = time.time()
        if not self.runtime.service:
            self._await_fetch(state)
        last_echo = time.time()
        last_check = 0.0

        def _progress(attempt: int, remaining: float, detail: str) -> None:
            nonlocal last_echo
            if self.runtime.service:
                # A redeploy late in a session has no startup grace left: the
                # wait itself is the activity that keeps the machine up.
                client = self.beacon(state)
                if client is not None:
                    client.try_request("POST", "/activity")
            if time.time() - last_echo >= 15:
                last_echo = time.time()
                # Say what the server is doing (downloading, loading, compiling),
                # not only that it is not up yet.
                tail = self._runtime_tail(state, 20)
                doing = next((line for line in reversed(tail) if line.strip()), "")
                doing = " ".join(doing.split())[-110:] if doing else f"last probe: {detail}"
                self.echo(
                    f"  starting {int(time.time() - started)}s "
                    f"(gives up in {int(remaining)}s) | {doing}"
                )

        def _abort() -> Optional[str]:
            nonlocal last_check
            # The health probe runs every 2 s; the provider is asked less often.
            if time.time() - last_check < PROVIDER_CHECK_S:
                return None
            last_check = time.time()
            gone = self._instance_gone(state)
            if gone:
                return gone
            reason = self._runtime_exited(state)
            if reason and _HOST_NETWORK_FAILURE.search(reason):
                # The model server died fetching weights over a broken network:
                # the machine's fault, so another host gets a chance.
                raise HostFailure(
                    f"model server did not start: {reason}",
                    reason="model download failed on this host's network",
                    instance=state.instance,
                )
            return reason

        try:
            wait_for_healthy(
                url,
                timeout=self.config.startup_timeout_s,
                interval=self.config.health_interval_s,
                on_attempt=_progress,
                should_abort=_abort,
            )
        except HealthTimeout as exc:
            # The startup clock ran out with the server still not answering. If
            # its process is alive and the instance is still there, the host was
            # just too slow - most often a 15 GB weight download on a slow pipe
            # (swarm, 2026-12-15). Hand it back as a host failure so the setup
            # loop rents a different machine (BadHosts prefers a new host/site);
            # a dead process or a vanished instance stays a config fault.
            if self._instance_gone(state) is None and self._runtime_exited(state) is None:
                raise HostFailure(
                    str(exc),
                    reason="model server not ready within the startup timeout (slow host)",
                    instance=state.instance,
                ) from exc
            raise
        self._wait_secondary_endpoints(state)
        client = self.beacon(state)
        if client is not None:
            client.mark_ready()
        self.events.emit(
            ev.RUNTIME_READY,
            endpoint=endpoint,
            startup_seconds=round(time.time() - started, 1),
        )
        self.echo(f"+ runtime ready: {endpoint}")

    def _wait_secondary_endpoints(self, state: RuntimeState) -> None:
        """Wait for every secondary model endpoint to pass health.

        A secondary that never comes up ends the wait with its own name in the
        error, just as the primary does — so a bad service fails the setup, it
        is not silently left dark.
        """
        instance = state.instance
        if instance is None:
            return
        for sm in self.config.served_models():
            if sm.is_primary:
                continue
            rt = runtime_registry.get(sm.config)
            url = instance.endpoint_url(sm.name)
            if not url:
                raise RuntimeStartupError(
                    f"the port for endpoint '{sm.name}' was never published by the provider; "
                    "cannot reach it (an instance created before this service was added needs "
                    "`gpu setup --recreate`)"
                )
            health = rt.health_url(url)
            self.echo(f"> waiting for {sm.name}: {rt.describe()} at {url}")

            def _progress(attempt: int, remaining: float, detail: str, _state=state) -> None:
                client = self.beacon(_state)
                if client is not None:
                    client.try_request("POST", "/activity")

            def _abort(_state=state, _name=sm.name) -> Optional[str]:
                gone = self._instance_gone(_state)
                if gone:
                    return gone
                # The service's own process ended (a kill for memory, an import
                # error): say so now instead of billing out the whole startup wait.
                return self._service_exited(_state, _name)

            try:
                wait_for_healthy(
                    health,
                    timeout=self.config.startup_timeout_s,
                    interval=self.config.health_interval_s,
                    on_attempt=_progress,
                    should_abort=_abort,
                )
            except RuntimeStartupError as exc:
                # Surface THIS endpoint's own log, not the primary's: a secondary
                # that never answers leaves the user blind otherwise.
                tail = self._endpoint_tail(state, sm.name, STARTUP_FAILURE_LOG_LINES)
                detail = (
                    "\nLast lines of its log:\n" + "\n".join("  " + line for line in tail)
                    if tail
                    else " (its log is empty or unreadable on the instance)"
                )
                raise RuntimeStartupError(
                    f"endpoint '{sm.name}' ({rt.describe()}) did not become healthy: {exc}."
                    + detail
                ) from exc
            self.echo(f"+ endpoint ready: {sm.name} at {url}")

    def _service_exited(self, state: RuntimeState, name: str) -> Optional[str]:
        """A secondary's job is no longer running: its reason, from its own log."""
        client = self.beacon(state)
        if client is None:
            return None
        try:
            jobs = JobClient(client).list()
        except (WatchdogUnavailable, JambuError):
            return None
        mine = [j for j in jobs if j.get("service") and self._endpoint_of(j) == name]
        if not mine or any(j.get("state") == "running" for j in mine):
            return None
        reason = f"the '{name}' server process exited on the instance"
        tail = self._endpoint_tail(state, name, STARTUP_FAILURE_LOG_LINES)
        return reason + (". Last lines of its log:\n" + "\n".join("  " + t for t in tail) if tail else " (its log is empty or unreadable)")

    def _runtime_exited(self, state: RuntimeState) -> Optional[str]:
        """The watchdog saw the model server process die: say why, from its log."""
        client = self.beacon(state)
        if client is None:
            return None
        snapshot = client.try_state()
        if not snapshot or snapshot.get("runtime_alive") is not False:
            return None
        reason = "the model server process exited on the instance"
        try:
            tail = client.logs("runtime", STARTUP_FAILURE_LOG_LINES)
        except WatchdogUnavailable:
            tail = []
        if not tail:
            return reason + " (its log is empty or unreadable)"
        return reason + ". Last lines of its log:\n" + "\n".join(
            "  " + line for line in tail
        )

    # ------------------------------------------------------------------
    # run (spec section 16)
    # ------------------------------------------------------------------

    def api_key_for(self, state: RuntimeState) -> str:
        # An instance from before generated keys runs without one; vLLM then
        # accepts any value, and OpenAI clients refuse an empty one.
        return state.api_key or self.config.runtime.api_key or "jambu-local"

    def served_model(self) -> str:
        """The name clients pass as `model` in OpenAI requests."""
        return self.config.model.served_name or self.config.model.id

    def benchmark(
        self,
        prompt: str = "Write a long, detailed explanation of how a CPU executes an instruction.",
        max_tokens: int = 128,
        requests: int = 3,
        estimate_tok_s: Optional[float] = None,
        requester: Optional[Callable[[], tuple[int, float]]] = None,
    ) -> dict[str, Any]:
        """Measure real decode tok/s against the live endpoint.

        Turns `gpu recommend`'s memory-bound estimate into a measurement on the
        card actually rented. Requires a ready machine with a model endpoint;
        ``requester`` is injectable so the path tests without a server.
        """
        from .benchmark import http_decode_request, run_benchmark

        state, _ = self._observe()
        if not state.has_instance() or state.state == InstanceState.STOPPED.value:
            raise ConfigError("no machine is up to benchmark; run `gpu setup` first")
        if not state.endpoint:
            raise ConfigError("the machine has no model endpoint yet; wait for `gpu eta` to read ready")
        if self.config.runtime.engine in ("none", "custom"):
            raise ConfigError(
                f"`gpu benchmark` measures a chat endpoint; this project's engine is "
                f"'{self.config.runtime.engine}'"
            )
        base_url = state.endpoint
        api_key = self.api_key_for(state)
        model = self.served_model()
        req = requester or (
            lambda: http_decode_request(base_url, api_key, model, prompt, max_tokens)
        )
        try:
            result = run_benchmark(req, requests=requests, estimate_tok_s=estimate_tok_s)
        except ValueError as exc:
            # No usable samples (the endpoint returned no tokens).
            raise ConfigError(f"benchmark produced no usable result: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - a dead/404 endpoint must not traceback
            # Reached most often when the model serves only /v1/chat/completions,
            # or the endpoint is not answering yet. A clean error, never a
            # traceback - especially after `gpu setup --benchmark` already paid
            # to provision.
            raise ConfigError(
                f"benchmark request to {base_url} failed: {exc}. The model may serve only "
                "/v1/chat/completions, or may not be ready yet (check `gpu eta`)."
            ) from exc
        out = result.to_dict()
        out["model"] = model
        out["endpoint"] = base_url
        return out

    def connection(self, state: RuntimeState) -> dict[str, Any]:
        """How an application reaches the model: the stable integration contract."""
        endpoint = state.endpoint
        return {
            "instance_id": state.instance_id,
            "state": state.state if state.instance_id else "none",
            "endpoint": endpoint,
            "base_url": f"{endpoint.rstrip('/')}/v1" if endpoint else None,
            "api_key": self.api_key_for(state) if endpoint else None,
            "model": self.served_model(),
            "engine": self.config.runtime.engine,
            "task": self._task(),
            "routes": self.runtime.routes(),
            "endpoints": self.endpoint_map(state),
            "hourly_cost_usd": state.hourly_cost_usd,
        }

    def endpoint_map(self, state: RuntimeState) -> list[dict[str, Any]]:
        """Every model endpoint on the instance: name, URL, base_url, routes.

        The primary is first. A secondary's URL comes from the persisted
        instance's published ports, so it is available offline too.
        """
        out: list[dict[str, Any]] = []
        for sm in self.config.served_models():
            if sm.is_primary:
                rt = self.runtime
                url = state.endpoint
                model = self.served_model()
            else:
                rt = runtime_registry.get(sm.config)
                url = state.instance.endpoint_url(sm.name) if state.instance else None
                model = sm.config.model.served_name or sm.config.model.id
            out.append(
                {
                    "name": sm.name,
                    "is_primary": sm.is_primary,
                    "endpoint": url,
                    "base_url": f"{url.rstrip('/')}/v1" if url else None,
                    "model": model,
                    "engine": sm.config.runtime.engine,
                    "routes": rt.routes(),
                }
            )
        return out

    def _task(self) -> Optional[str]:
        engine = self.config.runtime.engine
        if engine in ("vllm", "llama"):
            return "chat"
        if engine == "hf":
            return self.config.model.task
        return None

    def _endpoint(self, state: RuntimeState, name: str) -> dict[str, Any]:
        """The endpoint entry for ``name``, or a ConfigError listing valid ones."""
        endpoints = self.endpoint_map(state)
        for ep in endpoints:
            if ep["name"] == name:
                return ep
        valid = ", ".join(ep["name"] for ep in endpoints)
        raise ConfigError(f"no endpoint named '{name}' (available: {valid})")

    def workload_env(
        self, state: RuntimeState, workload_id: str, endpoint_name: str = "model"
    ) -> dict[str, str]:
        ep = self._endpoint(state, endpoint_name)
        endpoint = ep["endpoint"] or ""
        env: dict[str, str] = {
            "JAMBU_PROVIDER": self.provider.name,
            "JAMBU_INSTANCE_ID": state.instance_id or "",
            "JAMBU_WORKLOAD_ID": workload_id,
            "JAMBU_MODEL_ID": ep["model"],
        }
        if endpoint:
            env["JAMBU_GPU_ENDPOINT"] = endpoint
            env["OPENAI_BASE_URL"] = f"{endpoint.rstrip('/')}/v1"
            env["OPENAI_API_KEY"] = self.api_key_for(state)
        if state.instance and state.instance.ssh_host:
            env["JAMBU_SSH_HOST"] = state.instance.ssh_host
            env["JAMBU_SSH_PORT"] = str(state.instance.ssh_port or 22)
        env.update({k: str(v) for k, v in self.config.workload.env.items()})
        return env

    def run(self, command: Sequence[str], label: str = "", endpoint_name: str = "model") -> int:
        if not command:
            raise ConfigError("nothing to run: pass a command, e.g. `gpu run python x.py`")

        # Validate the endpoint name against the config before provisioning, so a
        # typo never rents a GPU only to fail once it is up.
        valid = {sm.name for sm in self.config.served_models()}
        if endpoint_name not in valid:
            raise ConfigError(
                f"no endpoint named '{endpoint_name}' (available: {', '.join(sorted(valid))})"
            )

        state = self.ensure_ready()
        manager = ExecutionManager(
            self.store,
            self.events,
            beacon=self.beacon(state),
            heartbeat_interval=self.config.heartbeat_interval_s,
        )
        record = manager.register(command, label=label)
        workload = Workload(
            id=record.id,
            command=list(command),
            label=record.label,
            cwd=self.config.workload.workdir or str(self.config.project_dir),
            env=self.workload_env(state, record.id, endpoint_name),
            mode=self.config.workload.mode,
        )

        returncode: Optional[int] = None
        try:
            with Heartbeat(
                record.id,
                self.config.heartbeat_interval_s,
                self.store,
                self.beacon(state),
            ):
                if workload.mode == "remote":
                    self.provider.require_capability("remote_exec")
                    execution = self.provider.run(state.instance, workload)
                else:
                    execution = manager.run_local(workload, record)
                returncode = execution.returncode
        finally:
            manager.finish(record, returncode)

        if returncode:
            raise WorkloadFailed(
                f"workload exited with code {returncode}", returncode=returncode
            )
        return 0

    # ------------------------------------------------------------------
    # keepalive / lease: hold the machine for work that makes no requests
    # ------------------------------------------------------------------

    @contextmanager
    def lease(self, label: str = "lease") -> Iterator[Optional[WorkloadRecord]]:
        """Hold the live machine open for the duration of the ``with`` block.

        A lease is just a workload with a running heartbeat, so it reuses the
        whole idle machinery: while it is alive the watchdog sees useful work
        and does not idle-shut-down, and the hard caps (max_lifetime, budget)
        still win over it. Yields the record, or ``None`` when no machine is up
        — the caller's work goes on either way, so a best-effort holder (an
        orchestrated mission) never crashes just because nothing is there to
        hold.
        """
        try:
            state, _ = self._observe()
        except Exception:  # noqa: BLE001 - a lease must never break the held work
            yield None
            return
        if not state.has_instance() or state.state == InstanceState.STOPPED.value:
            yield None
            return
        beacon = self.beacon(state)
        manager = ExecutionManager(
            self.store,
            self.events,
            beacon=beacon,
            heartbeat_interval=self.config.heartbeat_interval_s,
        )
        record = manager.register(["lease"], label=label or "lease")
        returncode: Optional[int] = 0
        try:
            with Heartbeat(
                record.id, self.config.heartbeat_interval_s, self.store, beacon
            ):
                yield record
        except BaseException:
            returncode = 1  # the held work failed; the lease ends either way
            raise
        finally:
            manager.finish(record, returncode)

    def keepalive(
        self,
        duration_s: float,
        label: str = "keepalive",
        sleeper: Callable[[float], None] = time.sleep,
    ) -> dict[str, Any]:
        """Hold a ready machine open for ``duration_s`` seconds, then release.

        The explicit form of :meth:`lease` for `gpu keepalive`: a renewable
        hold a user or an orchestrator can take while background work runs with
        no endpoint traffic. Raises if there is no machine to hold; the hard
        caps still apply, so this cannot keep a machine past max_lifetime.
        """
        if duration_s <= 0:
            raise ConfigError("--for must be a positive duration")
        state, _ = self._observe()
        if not state.has_instance() or state.state == InstanceState.STOPPED.value:
            raise ConfigError("no machine is up to hold; run `gpu setup` first")
        workload_id: Optional[str] = None
        with self.lease(label=label or "keepalive") as record:
            workload_id = record.id if record is not None else None
            sleeper(duration_s)
        return {"held_seconds": duration_s, "label": label or "keepalive",
                "workload_id": workload_id}

    # ------------------------------------------------------------------
    # jobs: any program, run on the machine itself (core/job.py)
    # ------------------------------------------------------------------

    def _job_client(self, start: bool) -> tuple[RuntimeState, JobClient]:
        """A ready machine with the current job runner loaded on its watchdog."""
        if not self.config.lifecycle.watchdog.enabled:
            raise ConfigError(
                "jobs run through the machine's watchdog; set lifecycle.watchdog.enabled: true"
            )
        if start:
            state = self.ensure_ready()
        else:
            state, _ = self._observe()
            if not state.has_instance():
                raise StateError("no machine for this project; `gpu setup` starts one")
            if state.state == InstanceState.STOPPED.value:
                raise StateError(
                    f"instance {state.instance_id} is stopped; `gpu setup` restarts it "
                    "(job files are on its disk)"
                )
        client = self.beacon(state)
        if client is None:
            raise StateError("the machine has no reachable watchdog; jobs cannot run on it")
        jobs = JobClient(client)
        jobs.ensure_runner()
        return state, jobs

    def job_env(self, state: RuntimeState) -> dict[str, str]:
        """What a job gets besides its own env: the model, over loopback."""
        env = {"JAMBU_PROVIDER": self.provider.name, "JAMBU_INSTANCE_ID": state.instance_id or ""}
        if self.config.runtime.engine != "none" and self.runtime.ports():
            port = self.config.runtime.port
            env.update(
                {
                    "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
                    "OPENAI_API_KEY": self.api_key_for(state),
                    "JAMBU_MODEL_ID": self.served_model(),
                }
            )
        return env

    def job_submit(
        self,
        directory: Path,
        command: Optional[str] = None,
        *,
        setup: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
        timeout: Optional[str] = None,
        label: Optional[str] = None,
        exclude: Sequence[str] = (),
        start: bool = True,
    ) -> dict[str, Any]:
        """Pack ``directory``, upload it and start the job. Returns its record."""
        directory = Path(directory).resolve()
        if not directory.is_dir():
            raise ConfigError(f"job directory not found: {directory}")
        manifest = load_manifest(directory)
        command = command or manifest.run
        if not command:
            raise ConfigError(
                "nothing to run: pass a command (`gpu job run -- python train.py`) "
                "or set run: in gpujob.yaml"
            )
        timeout = timeout or manifest.timeout
        timeout_s = parse_duration(timeout) if timeout else None
        lifetime = self.config.max_lifetime_s
        if lifetime and timeout_s and timeout_s > lifetime:
            raise ConfigError(
                f"the job may run {format_duration(timeout_s)} but lifecycle.max_lifetime "
                f"shuts the machine down after {format_duration(lifetime)}; raise "
                "max_lifetime in gpu.yaml (and the session budget, if set) to at least the timeout"
            )
        merged_env = dict(manifest.env)
        merged_env.update(env or {})

        state, jobs = self._job_client(start)
        record = self._submit(
            state,
            jobs,
            directory,
            command,
            setup=setup or manifest.setup,
            env={**self.job_env(state), **merged_env},
            exclude=list(manifest.exclude) + list(exclude),
            label=label or manifest.label or "",
            timeout_s=timeout_s,
        )
        self.echo(f"+ job {record['id']} running on instance {state.instance_id}")
        if lifetime and state.session_started_at:
            left = lifetime - (utc_now() - state.session_started_at)
            if timeout_s is None or timeout_s > left:
                self.echo(
                    f"! lifecycle.max_lifetime shuts this machine down in {format_duration(max(0.0, left))}"
                    ", even mid-job; what the job wrote by then is kept and downloaded"
                )
        return record

    def _submit(
        self,
        state: RuntimeState,
        jobs: JobClient,
        directory: Path,
        command: str,
        *,
        setup: Optional[str],
        env: dict[str, str],
        exclude: Sequence[str],
        label: str,
        timeout_s: Optional[float] = None,
        service: bool = False,
        digest: Optional[str] = None,
        pid_path: Optional[str] = None,
        log_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Upload ``directory`` and start ``command`` on the job runner."""
        job_id = new_job_id()
        with tempfile.TemporaryDirectory(prefix="gpu-job-") as tmp:
            bundle = Path(tmp) / "bundle.tar.gz"
            packed = build_bundle(directory, list(exclude), bundle)
            self.echo(
                f"> uploading {packed['files']} files ({packed['bytes'] / 1024**2:.1f} MB) as "
                f"{'model server' if service else 'job'} {job_id}"
            )
            if packed["files"]:
                jobs.upload(job_id, bundle)
        payload = {
            "command": command,
            "setup": setup,
            "env": env,
            "timeout_s": timeout_s,
            "label": label,
            "service": service,
            "digest": digest,
            # Where this service writes its own pid/log, so concurrent services
            # never clobber each other's (or the primary's). The job runner's
            # _service_publish reads these instead of the single global config.
            "pid_path": pid_path,
            "log_path": log_path,
        }
        started = jobs.start(job_id, payload)["job"]
        record = JobRecords(self.store.dir).update(
            job_id,
            label=label,
            command=command,
            setup=setup,
            directory=str(directory),
            instance_id=state.instance_id,
            hourly_cost_usd=state.hourly_cost_usd,
            submitted_at=utc_now(),
            state=started.get("state"),
            files=packed["files"],
            bundle_bytes=packed["bytes"],
            service=service,
        )
        self.events.emit(
            ev.JOB_SUBMITTED,
            job_id=job_id,
            instance_id=state.instance_id,
            label=label,
            files=packed["files"],
            bundle_bytes=packed["bytes"],
            service=service,
        )
        return record

    # ------------------------------------------------------------------
    # model servers deployed as service jobs (runtime/service.py)
    # ------------------------------------------------------------------

    def _service_runtimes(self) -> list[tuple[str, ModelRuntime]]:
        """Every model endpoint deployed as a service job: the primary when its
        engine is a service engine, plus each secondary (always hf/custom)."""
        out: list[tuple[str, ModelRuntime]] = []
        for served in self.config.served_models():
            rt = runtime_registry.get(served.config)
            if rt.service:
                out.append((served.name, rt))
        return out

    def _wanted_services(self, state: RuntimeState) -> list[tuple[str, Any, str]]:
        """(endpoint name, service spec, content digest) for every service to run."""
        wanted: list[tuple[str, Any, str]] = []
        for name, rt in self._service_runtimes():
            spec = rt.service_spec()  # type: ignore[attr-defined]
            spec.env["JAMBU_API_KEY"] = self.api_key_for(state)
            wanted.append((name, spec, spec.digest()))
        return wanted

    def _endpoint_runtime_paths(self, name: str) -> tuple[Optional[str], Optional[str]]:
        """Where a service endpoint writes its own pid and log on the instance.

        The primary endpoint keeps the runtime's standard paths, which the
        watchdog config's `runtime_pid_path`/`logs["runtime"]` also point at — so
        liveness and `gpu logs runtime` still judge the primary. A secondary gets
        its own per-name log and writes no runtime pid, so it never clobbers the
        primary's (the whole machine's liveness is still the primary's).
        """
        if name == "model":
            return self.runtime.runtime_pid_path(), self.runtime.runtime_log_path()
        return None, f"/var/log/jambu/service-{name}.log"

    @staticmethod
    def _endpoint_of(job: dict) -> str:
        """The endpoint name a running service job serves, read from its label.

        A service job is labelled ``service:<endpoint>``; a legacy job labelled
        plain ``service`` (from before named endpoints) is the ``model`` endpoint.
        """
        label = job.get("label") or ""
        prefix = SERVICE_LABEL + ":"
        if label.startswith(prefix):
            return label[len(prefix):]
        return "model"

    def _deploy_service(self, state: RuntimeState, force: bool = False) -> list[str]:
        """Reconcile the running service model servers with the configured set.

        Leaves a service running when its endpoint name and digest both match;
        (re)starts one that is missing or whose code/model changed; stops one no
        longer configured. Returns the job ids now serving.
        """
        client = self.beacon(state)
        if client is None or not self.config.lifecycle.watchdog.enabled:
            raise ConfigError(
                "a model server deployed as a service runs through the machine's "
                "watchdog; set lifecycle.watchdog.enabled: true"
            )
        # Right after boot the provider's port proxy can drop a request; a deploy
        # makes several reads, and one timeout must not end the setup.
        client.read_attempts = beacon_mod.READ_ATTEMPTS
        try:
            return self._deploy_service_with(state, client, force)
        finally:
            client.read_attempts = 1

    def _deploy_service_with(self, state: RuntimeState, client: WatchdogClient, force: bool) -> list[str]:
        jobs = JobClient(client)
        jobs.ensure_runner()
        wanted = self._wanted_services(state)
        wanted_names = {name for name, _, _ in wanted}
        running = [j for j in jobs.list() if j.get("service") and j.get("state") == "running"]
        by_name: dict[str, list[dict]] = {}
        for j in running:
            by_name.setdefault(self._endpoint_of(j), []).append(j)

        keep: list[str] = []
        to_start: list[tuple[str, Any, str]] = []
        to_cancel: list[dict] = []
        for name, spec, digest in wanted:
            existing = by_name.get(name, [])
            match = None if force else next((j for j in existing if j.get("digest") == digest), None)
            if match is not None:
                keep.append(str(match["id"]))
                self.echo(f"= model server {match['id']} ({name}) already running")
                to_cancel += [j for j in existing if str(j["id"]) != str(match["id"])]
            else:
                to_start.append((name, spec, digest))
                to_cancel += existing
        for j in running:  # services no longer configured
            if self._endpoint_of(j) not in wanted_names:
                to_cancel.append(j)

        seen: set[str] = set()
        for j in to_cancel:
            jid = str(j["id"])
            if jid in seen:
                continue
            seen.add(jid)
            self.echo(f"~ stopping model server {jid} ({self._endpoint_of(j)})")
            jobs.cancel(j["id"])
            self._wait_job_end(jobs, jid)

        started = list(keep)
        if to_start:
            client.mark_starting()
        for name, spec, digest in to_start:
            pid_path, log_path = self._endpoint_runtime_paths(name)
            record = self._submit(
                state,
                jobs,
                spec.directory,
                spec.command,
                setup=spec.setup,
                env=spec.env,
                exclude=spec.exclude,
                label=f"{SERVICE_LABEL}:{name}",
                service=True,
                digest=digest,
                pid_path=pid_path,
                log_path=log_path,
            )
            self.echo(f"+ model server {record['id']} starting ({name})")
            started.append(str(record["id"]))

        state.model_id = self.config.model.id
        self.store.save(state)
        return started

    def _wait_job_end(self, jobs: JobClient, job_id: str, timeout: float = 60.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if jobs.info(job_id).get("state") != "running":
                return
            time.sleep(1.0)
        raise RuntimeStartupError(f"the old model server {job_id} did not stop within {int(timeout)}s")

    def redeploy(self) -> RuntimeState:
        """Restart the model server on the running machine, same settings or not."""
        if not (self.runtime.service or self.config.has_services):
            raise ConfigError(
                "only hf/custom runtimes and secondary services redeploy in place; a vLLM "
                "or llama primary's command is fixed at rent time (`gpu setup --recreate`)"
            )
        with self.store.process_lock():
            state = self._reconcile(self.store.load())
            if not state.has_instance() or state.state == InstanceState.STOPPED.value:
                raise StateError("no running machine; `gpu setup` starts one and deploys the server")
            self._deploy_service(state, force=True)
            self._wait_runtime(state)
            state.starting = False
            state.state = InstanceState.READY.value
            # A successful redeploy means every server (primary and secondaries)
            # is up: clear the boot-in-progress markers and any prior failure so
            # `gpu eta` reports this repaired machine as ready.
            state.boot_started_at = None
            state.boot_kind = None
            state.last_setup_error = None
            state.touch()
            self.store.save(state)
            return state

    def _resolve_job(self, job_id: Optional[str]) -> str:
        if job_id:
            return job_id
        latest = JobRecords(self.store.dir).latest()
        if latest is None:
            raise StateError("no jobs in this project yet; `gpu job run` starts one")
        return str(latest["id"])

    def _job_summary(self, info: dict[str, Any], state: RuntimeState) -> dict[str, Any]:
        rate = state.hourly_cost_usd
        if info.get("elapsed_s") is None and info.get("started_at"):
            end = info.get("finished_at") or utc_now()
            info["elapsed_s"] = round(float(end) - float(info["started_at"]), 1)
        elapsed = info.get("elapsed_s")
        info["cost_usd"] = round(rate * elapsed / 3600.0, 4) if rate and elapsed else None
        return info

    def job_info(self, job_id: Optional[str] = None) -> dict[str, Any]:
        job_id = self._resolve_job(job_id)
        state, jobs = self._job_client(start=False)
        info = self._job_summary(jobs.info(job_id), state)
        JobRecords(self.store.dir).update(
            job_id, state=info.get("state"), returncode=info.get("returncode")
        )
        return info

    def job_log(self, job_id: Optional[str] = None, offset: int = 0, limit: Optional[int] = None) -> dict[str, Any]:
        job_id = self._resolve_job(job_id)
        _, jobs = self._job_client(start=False)
        data = jobs.log(job_id, offset, limit)
        data["job_id"] = job_id
        return data

    def job_follow(
        self,
        job_id: str,
        on_output: Callable[[str], None],
        offset: int = 0,
        poll_s: float = LOG_POLL_S,
    ) -> dict[str, Any]:
        """Stream the job's log until it ends; returns its final record."""
        _, jobs = self._job_client(start=False)
        while True:
            chunk = jobs.log(job_id, offset)
            if chunk.get("data"):
                on_output(chunk["data"])
            moved = chunk["offset"] != offset
            offset = chunk["offset"]
            if chunk.get("done") and not moved:
                break
            if not moved:
                time.sleep(poll_s)
        return self.job_finished(job_id)

    def job_finished(self, job_id: str) -> dict[str, Any]:
        info = self.job_info(job_id)
        if info.get("state") != "running":
            self.events.emit(
                ev.JOB_FINISHED,
                job_id=job_id,
                state=info.get("state"),
                returncode=info.get("returncode"),
                elapsed_s=info.get("elapsed_s"),
            )
        return info

    def job_pull(self, job_id: Optional[str] = None, dest: Optional[Path] = None) -> dict[str, Any]:
        """Download a job's outputs; a stopped machine is started for it and put back."""
        job_id = self._resolve_job(job_id)
        with self.store.process_lock():
            state = self._reconcile(self.store.load())
            woken = False
            if state.has_instance() and state.state == InstanceState.STOPPED.value:
                state = self._wake_for_outputs(state)
                woken = True
            try:
                _, jobs = self._job_client(start=False)
                result = self._pull_outputs(jobs, job_id, dest)
            finally:
                if woken:
                    self._settle_after_wake(state)
            return result

    def _pull_outputs(self, jobs: JobClient, job_id: str, dest: Optional[Path] = None) -> dict[str, Any]:
        target = Path(dest) if dest else self.config.project_dir / OUTPUTS_DIRNAME / job_id
        files = jobs.download_outputs(job_id, target)
        try:
            unsaved = bool(jobs.info(job_id).get("outputs_unsaved", False))
        except (StateError, WatchdogUnavailable):
            unsaved = True
        JobRecords(self.store.dir).update(
            job_id, outputs_dir=str(target), outputs=len(files), outputs_unsaved=unsaved
        )
        self.events.emit(ev.JOB_OUTPUTS_PULLED, job_id=job_id, files=len(files), dest=str(target))
        self.echo(f"+ job {job_id}: {len(files)} output files in {target}")
        return {"job_id": job_id, "outputs_dir": str(target), "files": files}

    # ------------------------------------------------------------------
    # job results are never deleted unseen
    # ------------------------------------------------------------------

    def unsaved_job_outputs(self, state: RuntimeState, jobs: Optional[JobClient] = None) -> list[str]:
        """Jobs on this instance whose results may not exist anywhere else.

        With ``jobs`` (the machine's runner) the machine's own answer is
        recorded locally, so it is still known once the machine is stopped.
        Without it, a job never confirmed saved counts as unsaved.
        """
        if not state.instance_id:
            return []
        records = JobRecords(self.store.dir)
        mine = {
            r["id"]: r
            for r in records.all()
            if r.get("instance_id") == state.instance_id and not r.get("service")
        }
        if jobs is not None and mine:
            remote = {r.get("id"): r for r in jobs.list()}
            for job_id, record in list(mine.items()):
                found = remote.get(job_id)
                # Gone from the machine: there is nothing left there to lose.
                unsaved = bool(found.get("outputs_unsaved", True)) if found else False
                if record.get("outputs_unsaved") != unsaved:
                    mine[job_id] = records.update(
                        job_id,
                        outputs_unsaved=unsaved,
                        **({"state": found.get("state")} if found else {}),
                    )
        return sorted(j for j, r in mine.items() if r.get("outputs_unsaved", True))

    def _reachable_jobs(self, state: RuntimeState) -> Optional[JobClient]:
        if not InstanceState(state.state).is_billable_compute:
            return None
        client = self.beacon(state)
        if client is None or not client.ping():
            return None
        jobs = JobClient(client)
        try:
            jobs.ensure_runner()
        except (StateError, WatchdogUnavailable):
            return None
        return jobs

    WAKE_RETRY_S = 3600.0

    def _wake_allowed(self) -> bool:
        """The guard restarts a machine for its results at most once an hour."""
        path = self.store.dir / "outputs-wake.json"
        try:
            last = float(json.loads(path.read_text()).get("at") or 0)
        except (OSError, ValueError, AttributeError):
            last = 0.0
        if utc_now() - last < self.WAKE_RETRY_S:
            return False
        self.store.ensure_dirs()
        path.write_text(json.dumps({"at": utc_now()}))
        return True

    def _save_job_outputs(
        self, state: RuntimeState, throttle: bool = False, finished_only: bool = False
    ) -> tuple[RuntimeState, list[str]]:
        """Download every unsaved job result. Returns the state and what is still unsaved.

        A stopped machine is started for it (and left running: the caller
        decides what happens to it next).
        """
        if not state.instance_id or not JobRecords(self.store.dir).all():
            return state, []
        jobs = self._reachable_jobs(state)
        unsaved = self.unsaved_job_outputs(state, jobs)
        if not unsaved:
            return state, []
        if jobs is None and state.state == InstanceState.STOPPED.value:
            if throttle and not self._wake_allowed():
                return state, unsaved
            try:
                state = self._wake_for_outputs(state)
            except JambuError as exc:
                self.events.emit(ev.JOB_OUTPUTS_KEPT, job_ids=unsaved, error=str(exc))
                self.echo(f"! could not start instance {state.instance_id} to fetch job results: {exc}")
                return state, unsaved
            jobs = self._reachable_jobs(state)
            if jobs is not None:
                unsaved = self.unsaved_job_outputs(state, jobs)
        if jobs is None:
            self.events.emit(ev.JOB_OUTPUTS_KEPT, job_ids=unsaved, error="watchdog unreachable")
            return state, unsaved
        if finished_only:
            done = {r.get("id") for r in jobs.list() if r.get("state") != "running"}
            unsaved = [j for j in unsaved if j in done]
        left = []
        for job_id in unsaved:
            try:
                self._pull_outputs(jobs, job_id)
            except (JambuError, WatchdogUnavailable, OSError) as exc:
                self.events.emit(ev.JOB_OUTPUTS_KEPT, job_ids=[job_id], error=str(exc))
                left.append(job_id)
        # A job still running was just pulled as far as it got; what it writes
        # after this is lost with the machine, but nothing it already wrote is.
        return state, left

    def _wake_for_outputs(self, state: RuntimeState) -> RuntimeState:
        """Start a stopped machine just far enough to reach its watchdog."""
        instance = state.instance
        if instance is None or not self.provider.capabilities.stop:
            raise StateError(f"instance {state.instance_id} cannot be started again")
        self.echo(f"> starting instance {instance.id} to download job results")
        # Drop the stale endpoint before the restart so a concurrent `gpu eta`
        # does not probe the dead address and call the machine ready.
        state.state = InstanceState.STARTING.value
        state.endpoint = None
        state.boot_started_at = time.time()
        state.boot_kind = "restart"
        self.store.save(state)
        try:
            instance = self.provider.start(instance)
        except BaseException:
            # The wake failed: leave the state STOPPED, not a phantom STARTING
            # that later reads as a billable running machine (which could let an
            # idle rule destroy a stopped machine that still holds job results).
            state.state = InstanceState.STOPPED.value
            state.boot_started_at = None
            state.boot_kind = None
            self.store.save(state)
            raise
        state.instance = instance
        state.mark_billable(True)
        state.mark_session_start()
        self.events.emit(ev.INSTANCE_STARTED, instance_id=instance.id, reason="job_outputs")
        self.store.save(state)
        instance = self._wait_running(state)
        state.instance = instance
        state.endpoint = instance.endpoint_url(ENDPOINT_NAME)
        watchdog_url = instance.endpoint_url("watchdog")
        if watchdog_url:
            state.watchdog.url = watchdog_url
        self.store.save(state)
        client = self.beacon(state)
        deadline = time.time() + 120
        while client is not None and time.time() < deadline:
            if client.ping():
                state.watchdog.last_contact = utc_now()
                state.watchdog.last_error = None
                return state
            time.sleep(5)
        raise StateError(f"the watchdog on instance {instance.id} did not answer after the restart")

    def _settle_after_wake(self, state: RuntimeState) -> None:
        """Put a machine started only for its results back the way policy wants it."""
        caps = self.provider.capabilities
        billing_stop = not caps.stop_eliminates_billing and not self.config.lifecycle.keep_disk
        if billing_stop and caps.destroy and not self.unsaved_job_outputs(state):
            action = policy.ACTION_DESTROY
        else:
            action = policy.ACTION_STOP
        try:
            self._terminate(state, action=action, reason="job_outputs_saved")
        except ProviderError:
            pass  # the watchdog still shuts an idle machine down
        self.store.save(state)

    def _protect_job_outputs(
        self, state: RuntimeState, decision: policy.Decision, locked: bool
    ) -> tuple[RuntimeState, policy.Decision]:
        """No automatic shutdown deletes job results nobody downloaded.

        Before one would, the results are downloaded into gpu-outputs/. A
        stopped machine kept only for them (a stop that still bills, without
        keep_disk) is started, emptied and destroyed. What cannot be fetched
        keeps the machine: stopped where the disk survives that, else as is.
        """
        caps = self.provider.capabilities
        stopped = state.state == InstanceState.STOPPED.value
        if (
            not decision.terminates
            and InstanceState(state.state).is_billable_compute
            and self.unsaved_job_outputs(state)
        ):
            # Fetch finished jobs' results while the machine is still up: then
            # the watchdog can destroy it when idle instead of keeping a disk.
            state, _ = self._save_job_outputs(state, finished_only=True)
            return state, decision
        if not decision.terminates:
            billing_stop = not caps.stop_eliminates_billing and not self.config.lifecycle.keep_disk
            if not (stopped and billing_stop and caps.destroy and not locked):
                return state, decision
            if not self.unsaved_job_outputs(state):
                return state, decision
            state, left = self._save_job_outputs(state, throttle=True)
            detail = dict(decision.detail)
            if not left:
                return state, policy.Decision(policy.ACTION_DESTROY, "job_outputs_saved", detail)
            detail["job_outputs_unsaved"] = left
            if InstanceState(state.state).is_billable_compute:
                return state, policy.Decision(policy.ACTION_STOP, "job_outputs_unsaved", detail)
            return state, policy.Decision(policy.ACTION_NONE, "job_outputs_unsaved", detail)

        if decision.action != policy.ACTION_DESTROY and caps.persistent_disk:
            return state, decision  # a stop keeps the disk, results included
        state, left = self._save_job_outputs(state, throttle=True)
        if not left:
            return state, decision
        detail = dict(decision.detail)
        detail["job_outputs_unsaved"] = left
        running = InstanceState(state.state).is_billable_compute
        if running and caps.stop and caps.persistent_disk:
            return state, policy.Decision(policy.ACTION_STOP, decision.reason, detail)
        if not running or decision.reason == policy.REASON_IDLE:
            return state, policy.Decision(policy.ACTION_NONE, "job_outputs_unsaved", detail)
        return state, decision

    def job_cancel(self, job_id: Optional[str] = None) -> dict[str, Any]:
        job_id = self._resolve_job(job_id)
        _, jobs = self._job_client(start=False)
        result = jobs.cancel(job_id)
        result["job_id"] = job_id
        return result

    def job_list(self) -> list[dict[str, Any]]:
        """This project's jobs: the machine's records, else the local ones."""
        records = {r["id"]: r for r in JobRecords(self.store.dir).all()}
        current: Optional[str] = None
        try:
            state, jobs = self._job_client(start=False)
            current = state.instance_id
            for remote in jobs.list():
                merged = records.get(remote["id"], {})
                merged.update(self._job_summary(dict(remote), state))
                records[remote["id"]] = merged
        except (StateError, WatchdogUnavailable):
            current = self.store.load().instance_id
        for record in records.values():
            # Its machine is gone: whatever it was doing ended with it.
            if record.get("state") == "running" and record.get("instance_id") != current:
                record["state"] = "lost"
        return sorted(records.values(), key=lambda r: r.get("submitted_at") or r.get("started_at") or 0)

    # ------------------------------------------------------------------
    # status (spec section 18)
    # ------------------------------------------------------------------

    def _observe(self) -> tuple[RuntimeState, bool]:
        """Reconciled state, or the last saved one when another command holds the lock."""
        try:
            with self.store.process_lock(timeout=READ_LOCK_WAIT_S):
                state = self._reconcile(self.store.load())
                self.store.save(state)
            return state, False
        except LockBusy:
            return self.store.load(), True

    def status(self) -> dict[str, Any]:
        state, busy = self._observe()

        cfg = self.policy_config(state.hourly_cost_usd)
        # The true local policy, before the idle-blind shim below blanks a field
        # for the decision only: drift must compare what gpu.yaml actually asks.
        clean_policy = cfg.to_dict()
        idle_skipped = self._idle_blind(state)
        if idle_skipped:
            cfg.idle_timeout_s = None
        snap = self.snapshot(state)
        decision = policy.evaluate(snap, cfg)
        if idle_skipped:
            decision.detail["idle_skipped"] = "watchdog_unreachable"
        remote = None
        client = self.beacon(state)
        if client is not None:
            remote = client.try_state()
        remote_policy = remote.get("policy") if isinstance(remote, dict) else None
        drift = policy.diff_policy(clean_policy, remote_policy) if remote_policy else {}
        serving = _serving_load(remote.get("last_probe")) if isinstance(remote, dict) else None

        return {
            "provider": self.provider.name,
            "instance_id": state.instance_id,
            "state": state.state if state.instance_id else "none",
            "serving": serving,
            "model": state.model_id or self.config.model.id,
            "endpoint": state.endpoint,
            "base_url": f"{state.endpoint.rstrip('/')}/v1" if state.endpoint else None,
            "endpoints": self.endpoint_map(state),
            "created_at": state.created_at,
            "age_seconds": snap.age_seconds() if state.created_at else None,
            "idle_seconds": snap.idle_seconds(cfg),
            "locked": snap.lock_active(cfg),
            "locked_until": state.locked_until,
            "hourly_cost_usd": state.hourly_cost_usd,
            "session_cost_usd": state.session_cost_usd,
            "session_started_at": state.session_started_at,
            "stopped_since": state.stopped_since,
            # Jobs whose results are only on the machine (as last known here).
            "job_outputs_unsaved": self.unsaved_job_outputs(state) if state.instance_id else [],
            "workloads": [
                {
                    "id": w.id,
                    "label": w.label,
                    "state": w.state,
                    "started_at": w.started_at,
                    "last_heartbeat": w.last_heartbeat,
                    "returncode": w.returncode,
                }
                for w in state.workloads.values()
            ],
            "decision": decision.to_dict(),
            "policy": clean_policy,
            # Fields where gpu.yaml and the live watchdog disagree: [field, local,
            # machine]. Empty when the watchdog cannot be read (nothing to compare).
            "policy_drift": [
                [field, change["new"], change["old"]] for field, change in drift.items()
            ],
            "policy_drift_fix": "gpu policy sync" if drift else None,
            "watchdog": {
                "enabled": self.config.lifecycle.watchdog.enabled,
                "installed": state.watchdog.installed,
                "url": state.watchdog.url,
                "reachable": remote is not None,
                "last_error": state.watchdog.last_error,
                "remote_state": remote,
            },
            "capabilities": self.provider.capabilities.__dict__,
            # True while another command (a setup) holds the lock: the state is
            # the one it last saved, not freshly asked of the provider.
            "busy": busy,
            # False when the provider could not be asked: everything above is
            # the last saved state, and the cost stops at that moment.
            "reconciled": not busy and not (state.instance_id and self.provider_error),
            "stale_reason": (
                f"provider not reachable: {self.provider_error}"
                if state.instance_id and self.provider_error
                else ("another command holds the lock" if busy else None)
            ),
            "last_seen": state.last_seen,
        }

    # ------------------------------------------------------------------
    # lock / unlock (spec section 11)
    # ------------------------------------------------------------------

    def set_deadline(self, until: float) -> float:
        """Tell the machine's watchdog to end it at `until` (it never moves back)."""
        with self.store.process_lock():
            state = self._reconcile(self.store.load())
            if not state.has_instance():
                raise StateError("no instance to set a deadline on")
            client = self.beacon(state)
            if client is None:
                raise StateError("no watchdog to carry the deadline")
            return float(client.set_deadline(until)["deadline_at"])

    def lock(self, ttl_seconds: Optional[float], reason: str = "") -> dict[str, Any]:
        if ttl_seconds is None and not self.config.lifecycle.allow_indefinite_lock:
            raise ConfigError(
                "indefinite locks are disabled. Pass `--for 2h`, or set "
                "lifecycle.allow_indefinite_lock: true in gpu.yaml."
            )
        with self.store.process_lock():
            state = self._reconcile(self.store.load())
            if not state.has_instance():
                raise StateError("no instance to lock")
            until = utc_now() + ttl_seconds if ttl_seconds else None
            client = self.beacon(state)
            if client is not None and client.try_request(
                "POST", "/lock", {"ttl_seconds": ttl_seconds, "reason": reason}
            ) is None:
                state.watchdog.last_error = "unreachable"
                self.echo(
                    "! the remote watchdog did not accept the lock; it may still stop "
                    "the instance. Check `gpu status`."
                )
            state.locked = True
            state.locked_until = until
            state.lock_reason = reason
            state.touch()
            self.store.save(state)
            self.events.emit(
                ev.INSTANCE_LOCKED,
                instance_id=state.instance_id,
                locked_until=until,
                reason=reason,
            )
            return {"locked": True, "locked_until": until}

    def unlock(self, reason: str = "manual") -> dict[str, Any]:
        with self.store.process_lock():
            state = self._reconcile(self.store.load())
            client = self.beacon(state)
            if client is not None:
                client.try_request("POST", "/unlock", {"reason": reason})
            state.locked = False
            state.locked_until = None
            state.lock_reason = ""
            state.touch()
            self.store.save(state)
            self.events.emit(ev.INSTANCE_UNLOCKED, instance_id=state.instance_id, reason=reason)
            return {"locked": False}

    # ------------------------------------------------------------------
    # stop / destroy
    # ------------------------------------------------------------------

    def stop(self, reason: str = "manual") -> dict[str, Any]:
        with self.store.process_lock():
            state = self._reconcile(self.store.load())
            if not state.has_instance():
                self.echo("= nothing to stop")
                return {"changed": False, "state": state.state}
            if state.state == InstanceState.STOPPED.value:
                self.echo(f"= instance {state.instance_id} is already stopped")
                return {"changed": False, "state": state.state}
            action = (
                policy.ACTION_STOP if self.provider.capabilities.stop else policy.ACTION_DESTROY
            )
            instance = state.instance
            self._terminate(state, action=action, reason=reason)
            self.store.save(state)
            result: dict[str, Any] = {"changed": True, "state": state.state, "action": action}
            if action == policy.ACTION_STOP:
                result.update(self._stopped_bill(instance))
            return result

    def adopt(self, instance_id: str) -> dict[str, Any]:
        """Take over a machine gpu rented whose project was lost (an orphan).

        Its project folder went away (a temp or session scratch folder), so no
        one held its watchdog token or model key. The provider still knows the
        machine, and some (Vast.ai) keep the boot script that carries both.
        With them the machine is reusable; without them it can still be
        watched, stopped and destroyed from here.
        """
        from . import sweep as sweep_mod
        from ..watchdog.builder import recover_boot_secrets

        with self.store.process_lock():
            state = self._reconcile(self.store.load())
            if state.has_instance():
                raise StateError(
                    f"this project already has machine {state.instance_id}; adopt from "
                    "another directory, or `gpu destroy` this one first"
                )
            owners = sweep_mod.tracked_by_projects(sweep_mod.ProjectRegistry().paths())
            owner = owners.get((self.provider.name, str(instance_id)))
            if owner is not None and owner.is_file() and owner.resolve() != self.config.source_path.resolve():
                raise ConfigError(
                    f"project {owner.parent} already tracks machine {instance_id}; run gpu there"
                )
            status = self.provider.status(Instance(id=str(instance_id), provider=self.provider.name))
            current = status.instance if status.exists else None
            if current is None:
                raise ConfigError(f"there is no machine {instance_id} in this {self.provider.display_name} account")
            if not is_jambu_label(current.label):
                raise ConfigError(
                    f"machine {instance_id} was not created by gpu (label {current.label!r}); not adopting it"
                )

            secrets_found: dict[str, Any] = {}
            try:
                script = self.provider.boot_script(current)
            except ProviderError:
                script = None
            if script:
                secrets_found = recover_boot_secrets(script, api_key_env=self.runtime.api_key_env)

            fingerprint = self.config.fingerprint()
            same_config = current.label.endswith(f"-{fingerprint[:6]}")
            reusable = same_config and bool(secrets_found.get("token"))
            state = RuntimeState()
            state.provider = self.provider.name
            state.instance_id = current.id
            state.instance = current
            state.fingerprint = fingerprint if same_config else f"adopted-{current.label}"
            state.model_id = self.config.model.id if same_config else None
            state.api_key = secrets_found.get("api_key") or self.config.runtime.api_key
            state.created_at = current.created_at or utc_now()
            state.session_started_at = state.created_at
            state.last_activity = utc_now()
            state.hourly_cost_usd = current.hourly_cost_usd
            state.endpoint = current.endpoint_url(ENDPOINT_NAME)
            state.state = status.state.value
            state.watchdog = WatchdogInfo(
                installed=bool(secrets_found.get("token")),
                token=secrets_found.get("token"),
                port=secrets_found.get("port") or self.config.lifecycle.watchdog.port,
                url=current.endpoint_url("watchdog"),
            )
            self.store.save(state)
            sweep_mod.ProjectRegistry().register(self.config.source_path)
            self.events.emit(
                ev.INSTANCE_ADOPTED,
                instance_id=current.id,
                label=current.label,
                watchdog=bool(secrets_found.get("token")),
                same_config=same_config,
            )
            state = self._reconcile(state)
            self.store.save(state)

        if reusable:
            nxt = "gpu setup reuses it (it restarts it if stopped); gpu destroy deletes it"
        elif not same_config:
            nxt = (
                "it was set up from a different gpu.yaml, so gpu setup will not reuse it: "
                "gpu destroy deletes it (or gpu setup --recreate replaces it)"
            )
        else:
            nxt = (
                "its watchdog key could not be recovered from the provider, so it cannot be "
                "reused safely: gpu destroy deletes it"
            )
        return {
            "instance_id": current.id,
            "state": state.state,
            "gpu": f"{current.gpu_count}x {current.gpu_name}".strip(),
            "hourly_cost_usd": current.hourly_cost_usd,
            "watchdog": bool(secrets_found.get("token")),
            "reusable": reusable,
            "next": nxt,
        }

    def _stopped_bill(self, instance: Optional[Instance]) -> dict[str, Any]:
        """What a stop leaves billing, said out loud (a stop that bills is easy to forget)."""
        if self.provider.capabilities.stop_eliminates_billing:
            return {"still_billing": False}
        from ..cli import timer as timer_mod
        from .durations import format_duration

        hourly = instance.stopped_hourly_cost_usd if instance else None
        per_day = round(hourly * 24, 2) if hourly else None
        timer_on = timer_mod.is_installed()
        ttl = self.config.stopped_ttl_s
        bill = f"~${per_day:.2f}/day" if per_day else "money"
        warning = f"stopped, but still billing {bill} for its disk"
        if ttl is None:
            warning += "; lifecycle.stopped_ttl is off, so it bills until `gpu destroy`"
        elif timer_on:
            warning += f"; the sweep timer has it destroyed after stopped_ttl ({format_duration(ttl)})"
        else:
            warning += (
                f"; it is destroyed after stopped_ttl ({format_duration(ttl)}) only if "
                "`gpu sweep --install-timer` is set up, and it is not. `gpu destroy` ends the bill now"
            )
        return {
            "still_billing": True,
            "stopped_cost_usd_per_day": per_day,
            "stopped_ttl_s": ttl,
            "sweep_timer_installed": timer_on,
            "warning": warning,
        }

    def destroy(self, reason: str = "manual", discard_outputs: bool = False) -> dict[str, Any]:
        with self.store.process_lock():
            state = self._reconcile(self.store.load())
            if not state.instance_id:
                # No machine, but a prior setup failure may linger; destroying
                # resolves it, so `gpu eta` stops reporting a stale failure.
                if state.last_setup_error is not None:
                    state.last_setup_error = None
                    self.store.save(state)
                self.echo("= nothing to destroy")
                return {"changed": False, "state": state.state}
            if not discard_outputs:
                # Results a job wrote are downloaded first, waking a stopped machine.
                state, left = self._save_job_outputs(state)
                if left:
                    self.store.save(state)
                    raise StateError(
                        f"job {', '.join(left)} wrote results that are not downloaded yet and "
                        "could not be fetched now; destroying the machine would delete them. "
                        "Retry, or run `gpu job pull`; `gpu destroy --discard-outputs` deletes them."
                    )
            self._terminate(state, action=policy.ACTION_DESTROY, reason=reason)
            self.store.save(state)
            return {"changed": True, "state": state.state}

    def _terminate(self, state: RuntimeState, action: str, reason: str) -> None:
        instance = state.instance or (
            Instance(id=state.instance_id, provider=self.provider.name)
            if state.instance_id
            else None
        )
        if instance is None:
            return
        instance_id = instance.id
        try:
            if action == policy.ACTION_DESTROY:
                self.provider.destroy(instance)
            else:
                self.provider.stop(instance)
        except ProviderError as exc:
            self.events.emit(
                ev.PROVIDER_ERROR, operation=action, instance_id=instance_id, error=str(exc)
            )
            raise

        # A deliberate stop or destroy resolves a prior setup failure; only the
        # setup-failure cleanup itself keeps the reason (it set it moments ago).
        if reason != "setup_failure":
            state.last_setup_error = None

        if action == policy.ACTION_DESTROY:
            state.clear_instance(InstanceState.DESTROYED.value)
            self.events.emit(ev.INSTANCE_DESTROYED, instance_id=instance_id, reason=reason)
            self.echo(f"- instance {instance_id} destroyed ({reason})")
        else:
            state.state = InstanceState.STOPPED.value
            state.starting = False
            # The endpoint and boot markers are gone with the running machine; a
            # restart assigns a new address, so `gpu eta` must not probe the old.
            state.endpoint = None
            state.boot_started_at = None
            state.boot_kind = None
            state.mark_billable(False)
            state.mark_stopped()
            if state.hourly_cost_usd:
                state.session_cost_usd = round(
                    state.hourly_cost_usd * state.accrued_billable_seconds() / 3600.0, 4
                )
            for record in state.workloads.values():
                if record.state in ("running", "queued"):
                    record.state = "failed"
                    record.finished_at = utc_now()
            self.events.emit(ev.INSTANCE_STOPPED, instance_id=instance_id, reason=reason)
            self.echo(f"- instance {instance_id} stopped ({reason})")

    # ------------------------------------------------------------------
    # guard (external controller path, spec section 14 alternative)
    # ------------------------------------------------------------------

    def guard_tick(self, apply: bool = True) -> dict[str, Any]:
        """Evaluate the lifecycle rule locally and optionally enforce it.

        The remote watchdog does this on the instance. This entry point exists
        for a scheduled external controller (CI job, cron) and for `status`.
        """
        with self.store.process_lock():
            state = self._reconcile(self.store.load())
            if not state.has_instance():
                self.store.save(state)
                return {"action": policy.ACTION_NONE, "reason": "no_instance"}

            cfg = self.policy_config(state.hourly_cost_usd)
            idle_skipped = self._idle_blind(state)
            if idle_skipped:
                cfg.idle_timeout_s = None
            snap = self.snapshot(state)

            if state.locked and snap.lock_expired(cfg):
                state.locked = False
                state.locked_until = None
                self.events.emit(ev.INSTANCE_UNLOCKED, reason="lock_expired")
                snap = self.snapshot(state)

            decision = policy.evaluate(snap, cfg)
            if idle_skipped:
                decision.detail["idle_skipped"] = "watchdog_unreachable"
            if apply:
                state, decision = self._protect_job_outputs(state, decision, snap.lock_active(cfg))
            if decision.terminates and apply:
                self.events.emit(
                    ev.LIFECYCLE_GUARD_TRIGGERED,
                    instance_id=state.instance_id,
                    action=decision.action,
                    reason=decision.reason,
                    **decision.detail,
                )
                self._terminate(state, action=decision.action, reason=decision.reason or "guard")
            self.store.save(state)
            return decision.to_dict()

    # ------------------------------------------------------------------
    # logs
    # ------------------------------------------------------------------

    def logs(self, limit: int = 200, source: Optional[str] = None) -> list[str]:
        return self.read_logs(limit, source)[1]

    def read_logs(
        self, limit: int = 200, source: Optional[str] = None
    ) -> tuple[str, list[str]]:
        """(source used, lines). ``source`` None means the runtime log when the
        watchdog can serve it, else the provider's container log."""
        services = [s.name for s in self.config.services]
        if source is not None and source not in LOG_SOURCES and source not in services:
            choices = ", ".join(LOG_SOURCES)
            if services:
                choices += ", or a service endpoint: " + ", ".join(services)
            raise ConfigError(f"unknown log source '{source}' (choose from {choices})")
        state, _ = self._observe()
        if not state.instance:
            raise StateError("no instance to read logs from")
        if source != "provider":
            name = source or "runtime"
            client = self.beacon(state)
            try:
                if client is None:
                    raise WatchdogUnavailable("no watchdog installed on this instance")
                return name, client.logs(name, limit)
            except WatchdogUnavailable as exc:
                if source is not None:
                    raise StateError(
                        f"cannot read the {source} log: {exc}. "
                        "`gpu logs --source provider` shows the container log instead."
                    ) from exc
        self.provider.require_capability("logs")
        stream = self.provider.logs(state.instance)
        lines = list(stream)
        return "provider", lines[-limit:]
