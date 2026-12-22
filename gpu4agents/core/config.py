"""gpu.yaml schema and loader (spec section 4).

gpu.yaml is the declarative desired-state Source of Truth. It describes
*what* should run and *how long it may live*. It never contains credentials
and never contains provider-specific API details.

gpu.yaml is a SHARED manifest across Jambu.ai Lab sub-projects, not a file
this tool owns exclusively - our config lives under one namespaced top-level
key (``gpu_runtime:``), so other Jambu tools can add their own keys to the
same file without colliding with ours:

    # gpu.yaml
    gpu_runtime:
      version: 1
      model: {id: ...}
      ...
    some_other_jambu_tool:
      ...

The legacy, unnamespaced ``config.yml`` / ``config.yaml`` (the whole document
IS the gpu-runtime config, no wrapper key) is still read for projects that
predate this convention or that intentionally want a gpu-runtime-only file.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .durations import parse_duration
from .errors import ConfigError
from .paths import project_state_dir

# Engines whose model server runs as a service job (serve/), not from the
# boot script: changing the model or the server code redeploys it on the same
# machine instead of renting a new one.
SERVICE_ENGINES = ("hf", "custom")
MODEL_TASKS = ("auto", "chat", "embeddings", "image", "transcription", "speech", "pipeline")

# gpu.yaml (namespaced, shared with other Jambu Lab tools) is searched first.
# jambu.yaml is the name before 0.9.1 and still loads; config.yml (flat,
# gpu-runtime-only) is the oldest fallback.
CONFIG_FILENAMES = ("gpu.yaml", "gpu.yml", "jambu.yaml", "jambu.yml", "config.yml", "config.yaml")
LEGACY_CONFIG_FILENAMES = ("jambu.yaml", "jambu.yml")
GPU_RUNTIME_KEY = "gpu_runtime"

# The model catalog (spec: "Choosing a model" doc) - a project's gpu.yaml
# references one entry by name instead of redeclaring the whole model/compute/
# runtime block per model, per project. Searched the same way as gpu.yaml
# itself (this directory, then parents), so one catalog can serve every
# sub-project in a repo without duplication.
CATALOG_FILENAMES = ("gpu.models.yaml", "gpu.models.yml", "jambu.models.yaml", "jambu.models.yml")
PROFILE_KEY = "model_profile"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Duration(str):
    """A duration string; ``.seconds`` is resolved at validation time."""


def _duration(field_name: str):
    def _validate(cls, v):  # noqa: N805
        try:
            parse_duration(v)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return v

    return field_validator(field_name)(classmethod(_validate))


class ProviderConfig(_Base):
    name: str = "vast"
    profile: str = "default"
    # An adapter that does not ship with gpu4agents: "./providers/acme.py:AcmeProvider"
    # (a file, relative to the config file) or "acme_gpu.provider:AcmeProvider"
    # (an importable module). Its class's `name` must equal `name` above.
    plugin: Optional[str] = None
    options: dict[str, Any] = Field(default_factory=dict)


class GpuConfig(_Base):
    min_vram_gb: int = 24
    count: int = 1
    name_filter: Optional[str] = None
    cuda_min: Optional[str] = None
    # Minimum GPU compute capability (architecture), e.g. 8.0 to require
    # Ampere or newer. Raised to what the runtime needs; see
    # ModelRuntime.required_compute_cap. Leave unset to accept the runtime's
    # own floor.
    compute_cap_min: Optional[float] = None

    @field_validator("count")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("compute.gpu.count must be >= 1")
        return v


class ComputeConfig(_Base):
    gpu: GpuConfig = Field(default_factory=GpuConfig)
    disk_gb: int = 80
    # Host RAM floor in GB, where the provider can filter on it (Vast). 0 = no floor.
    # A model loaded through the CPU (offload, diffusers) is killed on a small host.
    min_ram_gb: int = 0
    region: Optional[str] = None
    spot: bool = False
    image: Optional[str] = None
    # Machines to try when one fails to boot (bad network, stuck image pull)
    # before setup gives up. Each attempt rents a different host.
    host_attempts: int = 3

    @field_validator("host_attempts")
    @classmethod
    def _at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError("compute.host_attempts must be >= 1")
        return v


class ModelConfig(_Base):
    # Required to serve a model; a jobs-only project (runtime.engine: none) has none.
    id: str = ""
    revision: Optional[str] = None
    hf_token_env: Optional[str] = "HF_TOKEN"
    trust_remote_code: bool = False
    served_name: Optional[str] = None
    # What the model does, which picks the OpenAI routes the hf engine serves
    # (serve/hf/server.py). auto: the model card's pipeline_tag.
    task: str = "auto"

    @field_validator("task")
    @classmethod
    def _known_task(cls, v: str) -> str:
        if v not in MODEL_TASKS:
            raise ValueError(f"model.task must be one of {', '.join(MODEL_TASKS)}")
        return v


class RuntimeConfigSection(_Base):
    # vllm: chat models (safetensors). llama: GGUF chat models via
    # llama-server (OpenAI-native). hf: any other Hugging Face model (images,
    # speech, transcription, embeddings, any pipeline). custom: a server the
    # agent writes (runtime.service_dir, SERVING.md). none: bare machine for jobs.
    engine: Literal["vllm", "llama", "hf", "custom", "none"] = "vllm"
    port: int = 8000
    context_length: Optional[int] = 16384
    dtype: str = "auto"
    gpu_memory_utilization: float = 0.90
    tensor_parallel_size: Optional[int] = None
    max_num_seqs: Optional[int] = None
    api_key: Optional[str] = None

    # Escape hatch for any vLLM CLI flag this schema doesn't model explicitly
    # (vLLM adds flags faster than any fixed contract can track). Two forms,
    # composable, applied in this order - later wins on conflict:
    #   vllm_args: a structured {flag: value} map, flattened into --flag
    #     value pairs (see runtime/vllm.py::flatten_vllm_args for the exact
    #     rules - booleans, dicts/lists as JSON, dashes vs underscores).
    #   extra_args: a raw argv list, appended verbatim - for anything the
    #     structured form can't express (repeated flags, exotic syntax).
    vllm_args: dict[str, Any] = Field(default_factory=dict)
    extra_args: list[str] = Field(default_factory=list)

    # Agentic flows ride on vLLM's own OpenAI-compatible server - both
    # /v1/chat/completions (with tools) and /v1/responses (the OpenAI
    # Responses API) are already implemented there. Nothing for gpu to
    # build; these fields only turn on the right vLLM flags.
    #   auto -> guess a --tool-call-parser from model.id, enable if recognized
    #   on   -> require a resolvable parser (explicit tool_call_parser or a
    #           recognized model.id); fail validation otherwise
    #   off  -> never pass tool-calling flags
    tool_calling: Literal["auto", "on", "off"] = "auto"

    @field_validator("tool_calling", mode="before")
    @classmethod
    def _tool_calling_yaml_bool(cls, v: Any) -> Any:
        # YAML 1.1 (what PyYAML's safe_load speaks) reads a bare `on`/`off`
        # as the boolean True/False, not the string - a classic footgun (the
        # "Norway problem"). Accept the boolean so an unquoted `on`/`off` in
        # gpu.yaml still does what it looks like it does, instead of a
        # confusing "Input should be 'auto', 'on' or 'off'" error.
        if v is True:
            return "on"
        if v is False:
            return "off"
        return v

    tool_call_parser: Optional[str] = None

    # A "thinking" model streams its reasoning before its answer. vLLM's
    # --reasoning-parser splits that reasoning into reasoning_content and leaves
    # content clean (what agents want); without it the <think> block leaks into
    # every answer, including Claude Code's through the gateway.
    #   auto -> guess a --reasoning-parser from model.id, enable if recognized
    #   off  -> never pass the reasoning flag (raw content, think included)
    reasoning: Literal["auto", "off"] = "auto"

    @field_validator("reasoning", mode="before")
    @classmethod
    def _reasoning_yaml_bool(cls, v: Any) -> Any:
        # The YAML 1.1 "Norway problem" again: a bare on/off is a boolean.
        if v is True:
            return "auto"
        if v is False:
            return "off"
        return v

    reasoning_parser: Optional[str] = None
    # MCP server vLLM should route Responses-API tool calls to server-side
    # (a URL, or "demo" for vLLM's bundled demo server). Leave unset to let
    # the calling agent frameworks execute their own tools client-side.
    tool_server: Optional[str] = None

    # hf: pip packages the model needs beyond the task's defaults (a model
    # card that says `pip install kokoro`, for instance).
    packages: list[str] = Field(default_factory=list)
    # custom: the directory holding the server (gpujob.yaml + code), relative
    # to the project.
    service_dir: Optional[str] = None

    # llama engine: the GGUF quant tag to pull from the repo (model.id is the
    # GGUF repo), e.g. "Q5_K_XL" -> llama-server -hf <id>:Q5_K_XL. n_gpu_layers
    # None offloads every layer to the GPU; llama_args is the escape hatch for
    # any llama-server flag this schema doesn't model (flattened like vllm_args).
    quant: Optional[str] = None
    n_gpu_layers: Optional[int] = None
    llama_args: dict[str, Any] = Field(default_factory=dict)

    # vllm and llama: who downloads the weights. watchdog: the watchdog
    # fetches them over 32 connections before the server starts (falling back
    # to the server's own download when it cannot). server: the server
    # downloads them itself. auto: watchdog for llama (llama.cpp's -hf uses one
    # connection: 119 MB/s against 446 MB/s on an 8 Gbps host), server for vLLM
    # (huggingface_hub with hf_xet reached 1065 MB/s there, the fetcher 439).
    # The watchdog fetch needs the watchdog.
    fetch: Literal["auto", "watchdog", "server"] = "auto"


RESERVED_ENDPOINT_NAMES = frozenset({"model", "watchdog"})
_SERVICE_NAME_RE = re.compile(r"^[a-z][a-z0-9-]*$")


class ServiceConfig(_Base):
    """A secondary model server on the same instance, exposed as a named endpoint.

    A secondary rides the service-job path (serve/), so its engine must be in
    SERVICE_ENGINES (hf or custom) — a second vLLM is not supported. ``name`` is
    the endpoint name clients and ``gpu run --endpoint`` address it by.
    """

    name: str
    model: ModelConfig = Field(default_factory=ModelConfig)
    runtime: RuntimeConfigSection = Field(default_factory=RuntimeConfigSection)

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        if v in RESERVED_ENDPOINT_NAMES:
            names = ", ".join(sorted(RESERVED_ENDPOINT_NAMES))
            raise ValueError(f"service name '{v}' is reserved (the built-in endpoints are {names})")
        if not _SERVICE_NAME_RE.match(v):
            raise ValueError(f"service name '{v}' must be a lowercase slug matching [a-z][a-z0-9-]*")
        return v


class LockConfig(_Base):
    enabled: bool = False
    default_ttl: Optional[str] = "2h"

    _v_ttl = _duration("default_ttl")


class WatchdogConfig(_Base):
    """Independent lifecycle enforcement on the instance (spec section 14)."""

    enabled: bool = True
    port: int = 8777
    interval: str = "60s"

    _v_interval = _duration("interval")


class LifecycleConfig(_Base):
    max_lifetime: Optional[str] = "6h"
    idle_timeout: Optional[str] = "15m"
    auto_stop: bool = True
    auto_destroy: bool = False
    cleanup_on_setup_failure: bool = True
    allow_indefinite_lock: bool = False
    heartbeat_interval: str = "30s"
    heartbeat_grace: str = "5m"
    ssh_counts_as_activity: bool = False
    # Requests served by the model runtime count as activity, so an endpoint
    # in active use by something other than `gpu run` is not idled out.
    traffic_counts_as_activity: bool = True
    # How long an instance may sit STOPPED before it is destroyed. Matters
    # where a stopped instance still bills (storage); null keeps it forever.
    stopped_ttl: Optional[str] = "24h"
    # Where a stopped instance still bills storage (Vast.ai, a RunPod volume),
    # the guard destroys instead of stopping, so no bill outlives the session.
    # true keeps the disk (faster restart) and leaves removal to stopped_ttl,
    # which only `gpu guard` / `gpu sweep` on your computer can enforce.
    keep_disk: bool = False
    # Park the machine instead of letting it go: an idle machine stops and
    # keeps its disk (weights included) for this long, and the next
    # `gpu setup` restarts it in about a minute instead of renting a new one.
    # Sets keep_disk: true and stopped_ttl to this. The disk bills while
    # parked (Vast.ai, a RunPod volume). Off by default.
    park: Optional[str] = None
    lock: LockConfig = Field(default_factory=LockConfig)
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)

    _v_max = _duration("max_lifetime")
    _v_idle = _duration("idle_timeout")
    _v_hb = _duration("heartbeat_interval")
    _v_grace = _duration("heartbeat_grace")
    _v_stopped_ttl = _duration("stopped_ttl")
    _v_park = _duration("park")

    @model_validator(mode="after")
    def _sane(self) -> "LifecycleConfig":
        if self.park is not None and parse_duration(self.park):
            self.keep_disk = True
            self.stopped_ttl = self.park
        idle = parse_duration(self.idle_timeout)
        life = parse_duration(self.max_lifetime)
        if idle is not None and life is not None and idle > life:
            raise ValueError("lifecycle.idle_timeout must not exceed lifecycle.max_lifetime")
        if not self.auto_stop and not self.auto_destroy:
            # Not fatal, but the guard becomes advisory only.
            pass
        return self


class HealthConfig(_Base):
    # How often the CLI asks the model server whether it is up while it
    # starts (clamped to 2-30 s).
    interval: str = "2s"
    # How long the machine may take to reach running (mostly the image pull).
    boot_timeout: str = "30m"
    # How long that pull may go without progress before the host counts as
    # stalled; a stalled pull never resumes, so waiting out boot_timeout
    # only bills the dead host longer.
    pull_stall_timeout: str = "10m"
    # How long the model server may then take to answer its health check.
    startup_timeout: str = "10m"
    path: str = "/health"
    # A weight fetch slower than fetch_min_mbps over fetch_slow_timeout
    # counts as a host failure: the machine is replaced, like a stalled
    # image pull. off disables it.
    fetch_min_mbps: float = 200.0
    fetch_slow_timeout: Optional[str] = "2m"

    _v_interval = _duration("interval")
    _v_boot = _duration("boot_timeout")
    _v_stall = _duration("pull_stall_timeout")
    _v_fetch_slow = _duration("fetch_slow_timeout")
    _v_startup = _duration("startup_timeout")


class BudgetConfig(_Base):
    max_hourly_cost_usd: Optional[float] = None
    max_session_cost_usd: Optional[float] = None


class WorkloadConfig(_Base):
    mode: Literal["local", "remote"] = "local"
    env: dict[str, str] = Field(default_factory=dict)
    workdir: Optional[str] = None
    sync: bool = False


class ReasoningEffortPolicy(_Base):
    """How to reconcile a client's reasoning-effort value with what the served model accepts.

    Self-hosted servers vary: some want ``xhigh/medium/low`` and reject ``high``,
    some use the OpenAI ``high/medium/low``. Left at its no-op default the gateway
    forwards the value untouched; a project whose model has a different vocabulary
    sets ``map``/``supported`` here (in its own gpu.yaml, not in the tool).
    """

    map: dict[str, str] = Field(default_factory=dict)       # e.g. {"high": "xhigh"}
    supported: list[str] = Field(default_factory=list)      # empty = do not filter
    on_unsupported: str = "keep"                            # keep | drop | error

    @field_validator("on_unsupported")
    @classmethod
    def _choice(cls, v: str) -> str:
        if v not in ("keep", "drop", "error"):
            raise ValueError("on_unsupported must be keep, drop or error")
        return v


class GatewayConfig(_Base):
    """A managed local gateway: a stable 127.0.0.1 endpoint that follows the machine.

    It runs on the user's own host, forwards to the current instance's endpoint
    (re-read from state as it changes across re-rents) and applies an adapter that
    shapes requests for a given client: drop the client's own credentials, inject
    the instance key, rename the model to the served one, normalize reasoning effort.
    """

    enabled: bool = False
    adapter: str = "openai"                                 # openai | anthropic | none | <plugin>
    listen: str = "127.0.0.1:8080"
    model_rewrite: bool = True                              # rewrite request model -> served model
    inject_key: bool = True                                 # drop incoming auth, inject instance key
    reasoning_effort: ReasoningEffortPolicy = Field(default_factory=ReasoningEffortPolicy)
    # An adapter that does not ship with gpu4agents: "./gateway/acme.py:AcmeAdapter"
    # (a file, resolved against the process working directory, not the config file)
    # or "acme_pkg.gw:AcmeAdapter" (a module).
    plugin: Optional[str] = None
    options: dict[str, Any] = Field(default_factory=dict)

    @property
    def listen_host_port(self) -> tuple[str, int]:
        host, _, port = self.listen.rpartition(":")
        if not port.isdigit():
            raise ValueError(f"gateway.listen must be host:port, got {self.listen!r}")
        return (host or "127.0.0.1", int(port))


class DashboardConfig(_Base):
    """A read-only control-plane web UI: a host-wide status page over loopback.

    Shows every GPU, proxy and service this host can see (from the sweep
    registry + each project's state + gateway liveness) and runs a background
    reachability watch. Bound to 127.0.0.1 by default; a non-loopback bind
    requires a token (enforced at start) so the fleet is never served open.
    """

    enabled: bool = False
    listen: str = "127.0.0.1:8137"
    watch_interval: str = "15s"
    history: str = "20m"
    token_required_off_loopback: bool = True
    control_enabled: bool = True  # mutating routes on by default; still needs a token off loopback, confirm per action
    options: dict[str, Any] = Field(default_factory=dict)

    _v_watch = _duration("watch_interval")
    _v_history = _duration("history")

    @property
    def listen_host_port(self) -> tuple[str, int]:
        host, _, port = self.listen.rpartition(":")
        if not port.isdigit():
            raise ValueError(f"dashboard.listen must be host:port, got {self.listen!r}")
        return (host or "127.0.0.1", int(port))


class QueueHealthCheck(_Base):
    command: Optional[str] = None  # None = built-in CUDA check
    min_free_vram_gb: Optional[float] = None
    timeout: str = "2m"
    between_jobs: bool = True

    _v_timeout = _duration("timeout")


class QueueDefaults(_Base):
    timeout: str = "1h"
    max_cost_usd: Optional[float] = None
    deadline_margin: str = "10m"

    _v_timeout = _duration("timeout")
    _v_margin = _duration("deadline_margin")


class QueueConfig(_Base):
    """``gpu_runtime.queue``: present means queue mode. Credentials never live here."""

    backend: str = "local"  # "local" | "redis" | "module:factory"
    outputs: str = "local"  # "local" | "s3" | "module:factory"
    namespace: Optional[str] = None  # keyspace name on a shared backend; not a secret
    min_machines: int = 0
    max_machines: int = 1
    max_usd_per_hour: Optional[float] = None
    scale_up_after: str = "30s"
    jobs_per_machine: int = 1
    max_attempts: int = 3
    unresponsive_after: str = "5m"
    max_machine_lifetime: Optional[str] = None
    tick: str = "5s"
    preflight: Optional[str] = None  # "module:function"
    health_check: QueueHealthCheck = Field(default_factory=QueueHealthCheck)
    defaults: QueueDefaults = Field(default_factory=QueueDefaults)

    _v_scale = _duration("scale_up_after")
    _v_unresp = _duration("unresponsive_after")
    _v_life = _duration("max_machine_lifetime")
    _v_tick = _duration("tick")

    @field_validator("backend", "outputs")
    @classmethod
    def _no_urls(cls, v: str) -> str:
        if "://" in v:
            raise ValueError(
                "put the address in the environment (GPU_QUEUE_URL for the queue, "
                "GPU_OUTPUTS_URL for outputs), never in gpu.yaml; use a name here "
                "(local, redis, s3 or module:factory)"
            )
        return v

    @field_validator("namespace")
    @classmethod
    def _namespace_ok(cls, v: Optional[str]) -> Optional[str]:
        import re

        if v is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", v):
            raise ValueError("namespace must match [A-Za-z0-9_.-] and be 1-64 characters")
        return v

    @field_validator("min_machines")
    @classmethod
    def _min_ok(cls, v: int) -> int:
        if v < 0:
            raise ValueError("min_machines must be >= 0")
        return v

    @field_validator("max_machines", "jobs_per_machine", "max_attempts")
    @classmethod
    def _at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError("must be >= 1")
        return v

    @model_validator(mode="after")
    def _max_not_below_min(self) -> "QueueConfig":
        if self.max_machines < self.min_machines:
            raise ValueError(
                f"max_machines ({self.max_machines}) is below min_machines ({self.min_machines})"
            )
        return self

    @property
    def scale_up_after_s(self) -> float:
        return parse_duration(self.scale_up_after) or 0.0

    @property
    def unresponsive_after_s(self) -> float:
        return parse_duration(self.unresponsive_after) or 300.0

    @property
    def tick_s(self) -> float:
        return parse_duration(self.tick) or 5.0

    @property
    def max_machine_lifetime_s(self) -> Optional[float]:
        return parse_duration(self.max_machine_lifetime)


class RuntimeConfig(_Base):
    """The whole parsed gpu-runtime config (gpu.yaml's gpu_runtime: section, or a legacy config.yml)."""

    version: int = 1
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    runtime: RuntimeConfigSection = Field(default_factory=RuntimeConfigSection)
    lifecycle: LifecycleConfig = Field(default_factory=LifecycleConfig)
    health: HealthConfig = Field(default_factory=HealthConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)
    gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    queue: Optional[QueueConfig] = None
    # Secondary model servers on the same instance, each a named endpoint.
    services: list[ServiceConfig] = Field(default_factory=list)

    # Populated by the loader; not part of the YAML document.
    source_path: Optional[Path] = Field(default=None, exclude=True)
    profile_name: Optional[str] = Field(default=None, exclude=True)
    catalog_path: Optional[Path] = Field(default=None, exclude=True)

    @field_validator("version")
    @classmethod
    def _version(cls, v: int) -> int:
        if v != 1:
            raise ValueError(f"unsupported config version: {v} (expected 1)")
        return v

    @model_validator(mode="after")
    def _model_when_serving(self) -> "RuntimeConfig":
        if self.runtime.engine not in ("none", "custom") and not self.model.id:
            raise ValueError(
                f"model.id is required with runtime.engine: {self.runtime.engine} "
                "(use runtime.engine: none for a machine that only runs jobs)"
            )
        return self

    @model_validator(mode="after")
    def _validate_services(self) -> "RuntimeConfig":
        if not self.services:
            return self
        if not self.lifecycle.watchdog.enabled:
            raise ValueError(
                "services require lifecycle.watchdog.enabled: true "
                "(each secondary model server runs through the machine's watchdog)"
            )
        names = [s.name for s in self.services]
        if len(set(names)) != len(names):
            raise ValueError("service names must be unique")
        ports = [self.runtime.port] + [s.runtime.port for s in self.services]
        if len(set(ports)) != len(ports):
            raise ValueError(
                "every service runtime.port must be distinct and differ from the primary runtime.port"
            )
        for s in self.services:
            if s.runtime.engine not in SERVICE_ENGINES:
                allowed = ", ".join(SERVICE_ENGINES)
                raise ValueError(
                    f"service '{s.name}' runtime.engine must be one of {allowed} "
                    "(a second vllm/llama is not supported; secondaries ride the service-job path)"
                )
            if s.runtime.engine == "hf" and not s.model.id:
                raise ValueError(f"service '{s.name}' (engine hf) requires model.id")
        # VRAM footgun: a vLLM primary grabs gpu_memory_utilization (0.90 by
        # default), leaving nothing for a secondary. Require it be set on purpose.
        # "Explicit" = present in the merged config body (model_fields_set), so a
        # value a profile or the user supplied — even 0.90 — is an intentional
        # choice; only an untouched default is refused.
        if (
            self.runtime.engine == "vllm"
            and "gpu_memory_utilization" not in self.runtime.model_fields_set
        ):
            raise ValueError(
                "with services and a vllm primary, set runtime.gpu_memory_utilization "
                "explicitly (below the 0.90 default) to leave VRAM for the secondaries"
            )
        return self

    @property
    def serves_as_service(self) -> bool:
        return self.runtime.engine in SERVICE_ENGINES

    @property
    def has_services(self) -> bool:
        return bool(self.services)

    def served_models(self) -> "list[ServedModel]":
        """Every model endpoint on the instance: the primary, then each service.

        Each entry carries a RuntimeConfig the runtime registry can turn into a
        ModelRuntime — a secondary's is this config with its model/runtime swapped
        in and its own services cleared, so HfRuntime/CustomRuntime.service_spec()
        work on it unchanged (the copy keeps source_path for project_dir).
        """
        served = [ServedModel(name="model", config=self, is_primary=True)]
        for s in self.services:
            sub = self.model_copy(update={"model": s.model, "runtime": s.runtime, "services": []})
            served.append(ServedModel(name=s.name, config=sub, is_primary=False))
        return served

    def service_endpoint_ports(self) -> dict[int, str]:
        """Port -> endpoint name for each secondary service, for the provider to publish."""
        return {s.runtime.port: s.name for s in self.services}

    # -- convenience accessors, all in seconds ------------------------------

    @property
    def idle_timeout_s(self) -> Optional[float]:
        return parse_duration(self.lifecycle.idle_timeout)

    @property
    def max_lifetime_s(self) -> Optional[float]:
        return parse_duration(self.lifecycle.max_lifetime)

    @property
    def stopped_ttl_s(self) -> Optional[float]:
        return parse_duration(self.lifecycle.stopped_ttl)

    @property
    def heartbeat_interval_s(self) -> float:
        return parse_duration(self.lifecycle.heartbeat_interval) or 30.0

    @property
    def heartbeat_grace_s(self) -> float:
        return parse_duration(self.lifecycle.heartbeat_grace) or 300.0

    @property
    def watchdog_interval_s(self) -> float:
        return parse_duration(self.lifecycle.watchdog.interval) or 60.0

    @property
    def health_interval_s(self) -> float:
        return parse_duration(self.health.interval) or 2.0

    @property
    def boot_timeout_s(self) -> float:
        return parse_duration(self.health.boot_timeout) or 1800.0

    @property
    def pull_stall_timeout_s(self) -> Optional[float]:
        return parse_duration(self.health.pull_stall_timeout)

    @property
    def fetch_slow_timeout_s(self) -> Optional[float]:
        return parse_duration(self.health.fetch_slow_timeout)

    @property
    def startup_timeout_s(self) -> float:
        return parse_duration(self.health.startup_timeout) or 600.0

    @property
    def lock_default_ttl_s(self) -> Optional[float]:
        return parse_duration(self.lifecycle.lock.default_ttl)

    @property
    def project_dir(self) -> Path:
        return self.source_path.parent if self.source_path else Path.cwd()

    @property
    def state_dir(self) -> Path:
        return project_state_dir(self.project_dir)

    def fingerprint(self) -> str:
        """Identity of the *desired* runtime.

        Two configs with the same fingerprint may reuse the same instance
        (spec section 23 idempotency); a change means the running instance is
        incompatible with the requested runtime.

        MUST cover every field that feeds the actual `vllm serve` command
        line (see runtime/vllm.py::server_args()) - not just model/compute.
        The onstart script (and the command it launches) is baked in at
        instance CREATION time and re-executed verbatim on every subsequent
        provider-level start, INCLUDING a plain restart of a stopped
        instance - it is never regenerated for an existing instance. A field
        missing here means changing it (e.g. runtime.tool_calling) silently
        keeps serving the OLD command forever, no matter how many times the
        instance is stopped and restarted, while `gpu status` reports
        the NEW config as if it were live. Confirmed the hard way: flipping
        tool_calling on for an already-provisioned instance did nothing until
        this was fixed - only `--recreate` regenerates the onstart script.

        Known gap: the llama engine's argv is fixed the same way, but its
        `quant`, `n_gpu_layers` and `llama_args` are not hashed here yet, so
        changing them on an existing instance needs `--recreate`.
        """
        import hashlib
        import json

        material = {
            "provider": self.provider.name,
            "gpu": self.compute.gpu.model_dump(),
            "disk_gb": self.compute.disk_gb,
            "image": self.compute.image,
            "model": {
                "id": self.model.id,
                "revision": self.model.revision,
                "trust_remote_code": self.model.trust_remote_code,
                "served_name": self.model.served_name,
            },
            "runtime": {
                "engine": self.runtime.engine,
                "port": self.runtime.port,
                "context_length": self.runtime.context_length,
                "dtype": self.runtime.dtype,
                "gpu_memory_utilization": self.runtime.gpu_memory_utilization,
                "tensor_parallel_size": self.runtime.tensor_parallel_size,
                "api_key": self.runtime.api_key,
                "tool_calling": self.runtime.tool_calling,
                "tool_call_parser": self.runtime.tool_call_parser,
                "tool_server": self.runtime.tool_server,
                "vllm_args": self.runtime.vllm_args,
                "extra_args": self.runtime.extra_args,
            },
        }
        if self.serves_as_service:
            # The model and the server are deployed after boot (see
            # SERVICE_ENGINES), so they are not part of the machine's identity.
            material["model"] = None
            material["runtime"] = {
                key: material["runtime"][key] for key in ("engine", "port", "api_key")
            }
        if self.services:
            # A service's name, port and engine fix what the provider must
            # publish at instance-create time (ports are baked into the create
            # payload; a running container cannot gain a published port), so
            # they ARE machine identity. A service's model/code is NOT — it
            # redeploys in place through the service-job path, like the primary
            # service engine above. Add the key only when services exist, so a
            # single-model config's fingerprint is byte-for-byte unchanged.
            material["services"] = sorted(
                [s.name, s.runtime.port, s.runtime.engine] for s in self.services
            )
        blob = json.dumps(material, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


@dataclass
class ServedModel:
    """One model endpoint on the instance (see RuntimeConfig.served_models)."""

    name: str
    config: RuntimeConfig
    is_primary: bool


def find_config(start: Optional[Path] = None) -> Optional[Path]:
    """Walk up from ``start`` looking for a config file."""
    current = (start or Path.cwd()).resolve()
    for directory in [current, *current.parents]:
        for name in CONFIG_FILENAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def patch_provider(text: str, name: str, profile: Optional[str] = None) -> str:
    """Rewrite gpu.yaml's ``provider.name`` (and ``profile``, if given) in place.

    Line-based, not a full YAML dump: a dump would lose every comment and
    reorder keys the user wrote by hand, for a file this command only ever
    needs to touch in one small block. Works for ``provider:`` at any
    indentation (bare config.yml or nested under ``gpu_runtime:``) by
    tracking that line's own indent and treating anything deeper as inside
    the block - it does not need to know which shape the file is.
    """
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    block_indent: Optional[int] = None
    body_indent = "  "
    name_written = False
    profile_written = profile is None

    def close_block_if_open() -> None:
        nonlocal block_indent, profile_written
        if block_indent is not None and not profile_written:
            out.append(f"{body_indent}profile: {profile}\n")
            profile_written = True
        block_indent = None

    for line in lines:
        stripped = line.rstrip("\n")
        content_indent = len(stripped) - len(stripped.lstrip(" "))
        is_blank = not stripped.strip()
        if block_indent is not None and not is_blank and content_indent <= block_indent:
            close_block_if_open()
        if block_indent is None and not is_blank and re.match(r"^provider:\s*(#.*)?$", stripped.strip()):
            block_indent = content_indent
            out.append(line)
            continue
        if block_indent is not None and not is_blank:
            key_match = re.match(r"^(\s*)(name|profile)\s*:\s*.*$", line.rstrip("\n"))
            if key_match:
                body_indent = key_match.group(1)
                if key_match.group(2) == "name":
                    out.append(f"{body_indent}name: {name}\n")
                    name_written = True
                    continue
                if key_match.group(2) == "profile" and profile is not None:
                    out.append(f"{body_indent}profile: {profile}\n")
                    profile_written = True
                    continue
        out.append(line)
    close_block_if_open()
    if not name_written:
        raise ConfigError(
            "gpu.yaml has no provider.name in block style (provider:\\n  name: ...) "
            "to switch automatically; edit it by hand"
        )
    return "".join(out)


def find_catalog(start: Path) -> Optional[Path]:
    """Walk up from ``start`` looking for a model catalog file."""
    current = start.resolve()
    for directory in [current, *current.parents]:
        for name in CATALOG_FILENAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def load_catalog(path: Path) -> dict[str, Any]:
    """Load a model catalog: ``{profile-name: config-fragment}``."""
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(
            f"{path}: expected a YAML mapping of profile-name -> config fragment"
        )
    return _expand_env(raw)


def deep_merge(base: Any, override: Any) -> Any:
    """Recursively merge ``override`` onto ``base``; override wins on conflict.

    Dicts merge key by key (recursively); anything else (including lists) is
    replaced wholesale by ``override`` when present - a profile's
    ``extra_args`` list is not concatenated with the project's, it's swapped.
    """
    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for key, value in override.items():
            merged[key] = deep_merge(merged.get(key), value) if key in merged else value
        return merged
    return override


def _resolve_profile(body: dict[str, Any], config_dir: Path) -> tuple[dict[str, Any], Optional[str], Optional[Path]]:
    """Merge a ``model_profile:`` reference (if any) into ``body``.

    The project's own fields always win over the profile's - a profile is a
    set of defaults, not a lock. Returns (merged_body, profile_name, catalog_path).
    """
    profile_name = body.get(PROFILE_KEY)
    if profile_name is None:
        return body, None, None
    if not isinstance(profile_name, str):
        raise ConfigError(f"'{PROFILE_KEY}' must be a string, got {type(profile_name).__name__}")

    catalog_path = find_catalog(config_dir)
    if catalog_path is None:
        raise ConfigError(
            f"{PROFILE_KEY}: '{profile_name}' is set, but no "
            f"{'/'.join(CATALOG_FILENAMES)} was found in {config_dir} or any parent. "
            "Create one (see docs/CHOOSING_A_MODEL.md) or remove model_profile "
            "and declare model:/compute: directly."
        )
    catalog = load_catalog(catalog_path)
    if profile_name not in catalog:
        available = ", ".join(sorted(catalog)) or "<none defined>"
        raise ConfigError(
            f"{PROFILE_KEY} '{profile_name}' not found in {catalog_path} "
            f"(available: {available})"
        )
    fragment = catalog[profile_name]
    if not isinstance(fragment, dict):
        raise ConfigError(f"{catalog_path}: profile '{profile_name}' must be a mapping")

    overrides = {k: v for k, v in body.items() if k != PROFILE_KEY}
    merged = deep_merge(fragment, overrides)
    return merged, profile_name, catalog_path


def merge_runtime_overrides(path: Path, overrides: dict[str, Any]) -> dict:
    """Merge ``overrides`` into the ``runtime:`` section of gpu.yaml in place.

    Used by ``gpu recommend --write`` to apply a sizing recommendation (context
    length, max_num_seqs, FP8/MTP) in one step. Every other key in the document
    is preserved as data — including the sections other Jambu Lab tools own in a
    shared ``gpu_runtime:`` document — and the original file is copied to
    ``<name>.bak`` first. Comments and formatting are normalized (a pyyaml
    round-trip), so the caller should tell the user a backup was kept. ``vllm_args``
    is deep-merged, not replaced. Returns the merged runtime mapping.
    """
    text = path.read_text()
    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a YAML mapping at the top level")

    body = raw[GPU_RUNTIME_KEY] if GPU_RUNTIME_KEY in raw else raw
    if not isinstance(body, dict):
        raise ConfigError(f"{path}: '{GPU_RUNTIME_KEY}:' must be a mapping")
    runtime = body.get("runtime")
    if runtime is None:
        runtime = {}
        body["runtime"] = runtime
    if not isinstance(runtime, dict):
        raise ConfigError(f"{path}: 'runtime:' must be a mapping, got {type(runtime).__name__}")

    for key, value in overrides.items():
        if key == "vllm_args" and isinstance(value, dict):
            existing = runtime.get("vllm_args")
            merged = dict(existing) if isinstance(existing, dict) else {}
            merged.update(value)
            runtime["vllm_args"] = merged
        else:
            runtime[key] = value

    # Back up the true original, once: a second --write must not overwrite the
    # backup with the already-modified file and lose the real baseline.
    backup = path.with_name(path.name + ".bak")
    if not backup.exists():
        backup.write_text(text)
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
    return runtime


def load_config(path: Optional[Path] = None, start: Optional[Path] = None) -> RuntimeConfig:
    """Load and validate gpu.yaml (or legacy config.yml), raising ConfigError
    with a readable message.
    """
    resolved = Path(path).resolve() if path else find_config(start)
    if resolved is None:
        raise ConfigError(
            "no gpu.yaml (or config.yml) found in this directory or any "
            "parent. Run `gpu init` to create one."
        )
    if not resolved.is_file():
        raise ConfigError(f"config file not found: {resolved}")

    try:
        raw = yaml.safe_load(resolved.read_text()) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{resolved}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{resolved}: expected a YAML mapping at the top level")

    raw = _expand_env(raw)

    # gpu.yaml is shared with other Jambu Lab tools: our section lives
    # under gpu_runtime: and everything else in the document belongs to
    # someone else. A bare config.yml (no such key) IS the whole document.
    if GPU_RUNTIME_KEY in raw:
        body = raw[GPU_RUNTIME_KEY]
        if not isinstance(body, dict):
            raise ConfigError(
                f"{resolved}: '{GPU_RUNTIME_KEY}:' must be a mapping, got "
                f"{type(body).__name__}"
            )
    else:
        body = raw

    body, profile_name, catalog_path = _resolve_profile(body, resolved.parent)

    try:
        config = RuntimeConfig.model_validate(body)
    except Exception as exc:  # pydantic.ValidationError
        raise ConfigError(f"{resolved}: {_format_validation_error(exc)}") from exc

    config.source_path = resolved
    config.profile_name = profile_name
    config.catalog_path = catalog_path
    return config


def _expand_env(node: Any) -> Any:
    """Expand ``${VAR}`` references inside string values (never credentials in the file)."""
    if isinstance(node, dict):
        return {k: _expand_env(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand_env(v) for v in node]
    if isinstance(node, str) and "${" in node:
        return os.path.expandvars(node)
    return node


def _format_validation_error(exc: Exception) -> str:
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return str(exc)
    lines = []
    for err in errors():
        loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
        lines.append(f"{loc}: {err.get('msg')}")
    return "invalid configuration\n  - " + "\n  - ".join(lines)


DEFAULT_CONFIG_TEMPLATE = """\
# gpu.yaml - shared across Jambu.ai Lab sub-projects. This tool only reads
# the gpu_runtime: key below; add other tools' own top-level keys alongside
# it without conflict.
gpu_runtime:
  version: 1

  provider:
    name: vast
    profile: default

  compute:
    gpu:
      min_vram_gb: 24
      count: 1
    disk_gb: 80

  model:
    id: {model_id}

  runtime:
    engine: vllm
    port: 8000
    context_length: 16384

  lifecycle:
    max_lifetime: 6h
    idle_timeout: 15m
    stopped_ttl: 24h
    auto_stop: true
    auto_destroy: false
    traffic_counts_as_activity: true
    cleanup_on_setup_failure: true
    allow_indefinite_lock: false
    lock:
      enabled: false
    watchdog:
      enabled: true
      port: 8777
      interval: 60s

  health:
    interval: 2s
    boot_timeout: 30m
    pull_stall_timeout: 10m
    startup_timeout: 10m

  budget:
    max_hourly_cost_usd: 1.00
    max_session_cost_usd: 5.00
"""

# Appended by `gpu init --claude`: how `gpu claude` translates for Claude Code.
# The gateway is one per-user daemon (`gpu gateway`); this project is reached at
# http://HOST:PORT/<project> on it. Only the translation config lives here; the
# daemon's listen address is a user-level setting (`gpu gateway start --listen`).
CLAUDE_GATEWAY_BLOCK = """
  # Claude Code speaks Anthropic's /v1/messages; the gateway translates it to
  # vLLM's /v1/chat/completions (tool calls included) and follows the machine
  # across re-rents. `gpu claude` starts the daemon and launches Claude Code.
  gateway:
    enabled: true
    adapter: anthropic-openai
    # Claude Code asks for reasoning effort "high"; most self-hosted thinking
    # models (Qwen3.x and others) accept xhigh/medium/low and 400 on "high".
    # Map it, and drop any level the model does not list instead of failing.
    reasoning_effort:
      map:
        high: xhigh
      supported: [xhigh, medium, low]
      on_unsupported: drop
"""

# A machine that serves no model and only runs jobs (`gpu init --jobs`).
JOBS_CONFIG_TEMPLATE = """\
# gpu.yaml - shared across Jambu.ai Lab sub-projects. This tool only reads
# the gpu_runtime: key below.
gpu_runtime:
  version: 1

  provider:
    name: vast
    profile: default

  compute:
    gpu:
      min_vram_gb: {min_vram_gb}
      count: 1
    disk_gb: 80
    # Jobs install what they need on top of this image (gpujob.yaml setup:).
    image: pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

  runtime:
    engine: none

  lifecycle:
    max_lifetime: 6h
    idle_timeout: 15m
    stopped_ttl: 24h
    auto_stop: true
    auto_destroy: false
    watchdog:
      enabled: true
      port: 8777

  budget:
    max_hourly_cost_usd: 1.00
    max_session_cost_usd: 5.00
"""

# Any non-chat Hugging Face model behind OpenAI routes (`gpu init --model X`
# when the model card says image, speech, transcription, embeddings, ...).
SERVE_CONFIG_TEMPLATE = """\
# gpu.yaml - shared across Jambu.ai Lab sub-projects. This tool only reads
# the gpu_runtime: key below.
gpu_runtime:
  version: 1

  provider:
    name: vast
    profile: default

  compute:
    gpu:
      min_vram_gb: {min_vram_gb}
      count: 1
    disk_gb: 80
    image: pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

  model:
    id: {model_id}
    # {task_note}
    task: {task}

  runtime:
    # gpu's OpenAI-compatible server for Hugging Face models (SERVING.md).
    engine: hf
    port: 8000
    # Extra pip packages the model card asks for:
    packages: []

  lifecycle:
    max_lifetime: 6h
    idle_timeout: 15m
    stopped_ttl: 24h
    auto_stop: true
    auto_destroy: false
    traffic_counts_as_activity: true
    watchdog:
      enabled: true
      port: 8777

  health:
    # Installing the libraries and downloading the weights both happen here.
    startup_timeout: 30m

  budget:
    max_hourly_cost_usd: 1.00
    max_session_cost_usd: 5.00
"""

# A model server the agent writes itself (`gpu init --engine custom`).
CUSTOM_CONFIG_TEMPLATE = """\
# gpu.yaml - shared across Jambu.ai Lab sub-projects. This tool only reads
# the gpu_runtime: key below.
gpu_runtime:
  version: 1

  provider:
    name: vast
    profile: default

  compute:
    gpu:
      min_vram_gb: {min_vram_gb}
      count: 1
    disk_gb: 80
    image: pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

  model:
    # Passed to the server as JAMBU_MODEL_ID (optional).
    id: {model_id}

  runtime:
    # Your own server, in {service_dir}/ (gpujob.yaml + code). Contract:
    # https://gpu4agents.jambu.ai/serving.md
    engine: custom
    service_dir: {service_dir}
    port: 8000

  lifecycle:
    max_lifetime: 6h
    idle_timeout: 15m
    stopped_ttl: 24h
    auto_stop: true
    auto_destroy: false
    traffic_counts_as_activity: true
    watchdog:
      enabled: true
      port: 8777

  health:
    startup_timeout: 30m

  budget:
    max_hourly_cost_usd: 1.00
    max_session_cost_usd: 5.00
"""

# Legacy shape: the whole document IS the gpu-runtime config, no wrapper key.
# Still accepted by load_config() for config.yml / config.yaml.
DEFAULT_CONFIG_TEMPLATE_FLAT = """\
version: 1

provider:
  name: vast
  profile: default

compute:
  gpu:
    min_vram_gb: 24
    count: 1
  disk_gb: 80

model:
  id: {model_id}

runtime:
  engine: vllm
  port: 8000
  context_length: 16384

lifecycle:
  max_lifetime: 6h
  idle_timeout: 15m
  stopped_ttl: 24h
  auto_stop: true
  auto_destroy: false
  traffic_counts_as_activity: true
  cleanup_on_setup_failure: true
  allow_indefinite_lock: false
  lock:
    enabled: false
  watchdog:
    enabled: true
    port: 8777
    interval: 60s

health:
  interval: 2s
  boot_timeout: 30m
  pull_stall_timeout: 10m
  startup_timeout: 10m

budget:
  max_hourly_cost_usd: 1.00
  max_session_cost_usd: 5.00
"""
