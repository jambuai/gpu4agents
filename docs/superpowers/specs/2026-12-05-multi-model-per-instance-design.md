# Multi-model serving on one instance — design

Status: draft, awaiting approval
Date: 2026-12-05

## Intent and why

Today `gpu4agents` serves exactly one model per rented instance. That is a
contract baked into the code, not a hardware limit: `ENDPOINT_NAME = "model"`
(`runtime/base.py:54`) is the only model endpoint the engine knows, used in
five places in `core/engine.py` always alongside `"watchdog"`. `RuntimeConfig`
carries one `model:` and one `runtime:` block; `model_profile` swaps which one
loads, so it substitutes a model, never adds one.

An agent that needs two models at once on the same card — the real case is a
vLLM chat/code model next to a Whisper transcription server — has no supported
way to get it. You *can* SSH in and start a second server by hand, and the GPU
would hold both (a quantized code model plus Whisper fits a single large card
with room to spare). But the second process is then invisible to the pieces
that matter: the idle watchdog measures activity against the one `activity_probe`
it was given, so it can stop the instance mid-transcription believing it is
idle; and `gpu status` / `gpu run` only know the one endpoint, so the second
server is unaddressable through the tool.

We are fixing the tool so it knows about more than one model server per
instance: each a named endpoint, all counted by the idle watchdog, all
addressable.

## Goals

- One instance serves a **primary** model (as today) plus zero or more
  **secondary** model servers, each a named endpoint.
- The idle watchdog counts activity across **every** endpoint; the instance is
  idle only when all of them have been quiet for `idle_timeout`. A request to
  any endpoint keeps the whole instance alive.
- `gpu status` / `gpu connection` show every endpoint (name, URL, routes,
  health); `gpu run` can target one by name.
- Existing single-model `gpu.yaml` files keep working unchanged; already-booted
  machines keep working through `gpu adopt`.
- VRAM over-commit is caught as a config/validation footgun, not an opaque
  OOM at model load.

## Non-goals

- Two vLLM servers on one instance. vLLM is launched by the boot script as the
  primary; secondaries ride the existing *service-job* path, which only the
  `hf` and `custom` engines use. A secondary must be `hf` or `custom`. (The
  primary may still be `vllm`, `hf`, or `custom`.)
- Per-endpoint autoscaling, or the queue/pool scaling N endpoints independently.
- Teaching the gateway (`gpu4agents/gateway/`) to multiplex endpoints. v1 leaves
  the gateway pointed at the primary; secondary endpoints are reached directly
  at their own URL or via `gpu run --endpoint`. Gateway multiplexing is a noted
  follow-up, not part of this.
- Fitting the models to VRAM precisely. We cannot compute real fit from config
  (quantization, KV cache, activation peaks are not in the YAML). We catch the
  obvious footgun and let anything subtler surface as a per-service startup
  failure with its log.

## Anti-goals (would make this a failure even if it ran)

- A secondary server that the watchdog does not count — i.e. the idle timer
  could still kill an instance while a secondary is actively serving. If we ship
  multi-serve without fixing idle aggregation, we have shipped the bug the user
  reported, dressed as a feature.
- Silently changing the endpoint name of a single-model project (it must stay
  `model`), which would break every script and saved connection pointing at it.

## Constraints

- Runtime is **stdlib-only** on the instance; the watchdog agent is inlined,
  compacted, and travels inside a size-capped provider field (Vast: 16 KB after
  deflate). Added watchdog config must stay small and the agent must stay
  stdlib-only.
- The service-job mechanism (`runtime/service.py`) is **one service per machine
  today**: `_deploy_service` stops every running service and starts the one
  configured, identified by a content digest. Supporting N concurrent services
  is the core change, not an add-on.
- Three providers (vast, runpod, lambda) each publish the runtime port as the
  `"model"` endpoint (`ports[self.config.runtime.port] = "model"`). Each must
  learn to publish one named port per service.
- `lifecycle.watchdog.enabled: true` is required for any service engine (the
  service is a job the watchdog's runner starts); that stays true for secondaries.

## Approaches considered

**A — Sidecar list (chosen).** Keep `model:`/`runtime:` as the primary endpoint,
unchanged. Add an optional `services:` list of named `{model, runtime}` blocks,
each deployed through the service-job path that already exists for `hf`/`custom`.
The engine stops assuming a single `"model"` endpoint; the watchdog aggregates
activity across all; providers publish one port per service. Smallest surface
that delivers the real case, breaks no existing config, and grows into B later.

**B — Symmetric endpoint list (rejected).** Replace singular `model:`/`runtime:`
with a list where every endpoint is first-class and equal. Conceptually cleaner,
but it is a larger schema break, needs a back-compat shim to read old files, and
touches more code — while delivering nothing extra for the case at hand. Not now.

**Manual SSH sidecar (rejected).** Start the second server by hand over SSH.
Costs no code but reproduces the reported bug: invisible to the idle watchdog
(stop-mid-transcription) and to `gpu status`/`run`. The whole point is to make
the tool aware, so this is a non-fix.

## The design (approach A)

### Config schema (`core/config.py`)

Add an optional `services: list[ServiceConfig]` to `RuntimeConfig`. A
`ServiceConfig` is a named reuse of the existing blocks:

```yaml
gpu_runtime:
  model:   { id: Qwen/Qwen2.5-Coder-7B-Instruct }     # primary, unchanged
  runtime: { engine: vllm, port: 8000, gpu_memory_utilization: 0.70 }
  services:                                            # NEW, optional
    - name: transcription
      model:   { id: openai/whisper-large-v3, task: transcription }
      runtime: { engine: hf, port: 8001 }
```

- `ServiceConfig = { name: str, model: ModelConfig, runtime: RuntimeConfigSection }`.
- `name` is the endpoint name: unique across services, matching a safe slug
  (`[a-z][a-z0-9-]*`), and **not** the reserved `model` or `watchdog`.
- Validation (`@model_validator`):
  - every service `runtime.engine` is `hf` or `custom` (service-job engines);
  - every `runtime.port` is distinct, and distinct from the primary port;
  - `services` requires `lifecycle.watchdog.enabled: true`;
  - **VRAM footgun:** if `services` is non-empty and the primary is `vllm` with
    `gpu_memory_utilization` **absent from the merged config body**, fail with a
    message to set it explicitly lower to leave room for the secondaries. "Absent
    from the merged body" — not "value == 0.90" — is the test: a value a
    `model_profile` or the user supplied, even `0.90`, counts as an explicit,
    intentional choice and passes. Detect it with field-presence through the
    deep-merged dict (pydantic `model_fields_set`), never by comparing to the
    default. This is a deliberately blunt check (see non-goals); it catches the
    one mistake that reliably OOMs.
  - **Secondary must be countable (honors the anti-goal):** every secondary must
    expose an activity signal the watchdog can read. This is true *by
    construction* — `ServiceRuntime.activity_probe()` already returns a
    `/metrics` probe for both `hf` and `custom`, so every secondary declares one
    and the idle aggregation counts it. `hf` secondaries implement the contract
    themselves (the bundled server emits `jambu_requests_running`/`_total`). For
    `custom` secondaries the contract is load-bearing and SERVING.md states it:
    the server **must** expose `/metrics` with `jambu_requests_running`/`_total`.
    Honest limit: we cannot introspect a user's custom server at config time to
    prove it complies; a custom secondary that does not implement the contract
    has its probe read as zero traffic (logged on the instance as
    `activity_probe_error` / flat counters) and is simply not counted — the one
    way a secondary can still be uncounted. We document this sharply rather than
    pretend a config-time check can catch it.
- `model_profile` merge (`config.py:681`) composes with `services` unchanged —
  a profile sets the primary; `services` is authored alongside it.

### Machine identity vs. in-place redeploy (`core/config.py::fingerprint`)

The engine decides reuse-vs-recreate on `RuntimeConfig.fingerprint()`
(`config.py:570-627`); it already strips a service engine's model/code so the
primary can redeploy in place without re-renting. `services` must split the
same way, or we ship a silent dead-port bug:

- **In the fingerprint (machine identity):** each service's `name`, `port`, and
  `engine`, as a sorted list. These fix what the provider must publish at
  create time (ports are baked into the Vast create payload; a running container
  cannot gain a published port). Change the *set* of service ports/names/engines
  → fingerprint changes → setup requires `--recreate`.
- **Not in the fingerprint (deployable in place):** each service's `model`,
  `runtime` settings, and `custom` code. Change only these → in-place redeploy
  through the service-job reconcile, no new machine.
- `_deploy_service`'s "start any wanted service not yet running" therefore only
  ever starts a service whose port already exists on the machine. A newly-added
  service port is unreachable until recreate, and the fingerprint forces exactly
  that — so the reconcile never promises a port it cannot open.

### Engine (`core/engine.py`)

- Introduce a small internal notion of "the set of model servers": the primary
  (when its engine is a service engine, or the boot-started primary) plus each
  `services[]` entry. Keep `ENDPOINT_NAME = "model"` as the primary's name;
  each service's endpoint name is its `name`.
- `_ports()` / `self.runtime.ports()` aggregate the primary port plus every
  service port, so the provider opens them all.
- Generalize `_deploy_service` from "stop all, start the one" to **reconcile a
  set**: for each wanted service compute its digest; leave a running service
  with a matching name+digest alone; stop a running service whose name is gone
  or whose digest changed; start any wanted service not yet running. Each
  service job is labelled with its endpoint name so the reconcile can match by
  name, not just digest. `redeploy()` reconciles the whole set.
- `_wait_runtime` waits for every wanted endpoint to pass health, not just the
  primary; a service that dies while loading ends the wait with *its* log
  (today's behaviour, applied per service).
- The five `instance.endpoint_url(ENDPOINT_NAME)` sites keep resolving the
  primary for `state.endpoint`; secondary URLs come from
  `instance.endpoints[name]`.

### Watchdog (`watchdog/builder.py`, `watchdog/agent_body.py`)

- The agent config today carries one `activity_probe`, one `runtime_pid_path`,
  one `runtime_log_path`. Extend it to carry a **list of probes**, one per
  served endpoint: `{name, activity_probe?, runtime_pid_path?, runtime_log_path?}`.
- Idle aggregation: `last_activity` becomes the **max** over all probes; the
  machine is idle only when **every** probe has been quiet for `idle_timeout`.
  A request to any endpoint bumps the shared `last_activity`. This is the line
  that fixes the reported bug.
- Liveness/logs: track each endpoint's pid and log; `/logs` can name any of
  them. A dead primary still ends startup as today; a dead secondary is
  surfaced per endpoint.
- Back-compat: `gpu adopt` reads config from a machine that may have booted with
  the old singular keys — the agent reads the list form when present and falls
  back to the singular keys, so an already-running machine keeps working.
- Size: the probe list is a few short dicts; stays well inside the deflated
  size cap. Agent stays stdlib-only.

### Providers (`providers/{vast,runpod,lambda}`)

Each provider's `_wanted_ports()` builds `ports[runtime.port] = "model"` plus
`ports[watchdog_port] = "watchdog"`. Add one entry per service:
`ports[service.runtime.port] = service.name`. The mappers already build
`endpoints[name] = Endpoint(...)` from whatever names they are given, so once
the ports carry service names the `endpoints` dict fills in with no mapper
change. (Confirm each of the three providers routes through the same
`_wanted_ports()` shape; the greps say they do.)

### CLI (`cli/status.py`, `cli/run.py`, `cli/inspect.py`/connection)

- `gpu status` / `gpu connection`: list every endpoint — name, URL, routes,
  health — instead of the single `endpoint` row. The primary stays first.
- `gpu run`: add `--endpoint NAME` (default `model`) selecting which endpoint's
  base URL to hit. Everything else about `run` is unchanged.
- Dashboard (`dashboard/`): show the endpoint list per instance. Keep minimal —
  reuse the status payload.

### Docs

- `SERVING.md`: a section on serving several models on one instance — the
  `services:` block, the hf/custom-only rule for secondaries, the VRAM headroom
  note, and the worked vLLM-chat + Whisper example.
- `CONFIG.md`: the `services:` schema reference.
- `CHANGELOG.md`: the feature, in the house voice.

### Tests

- Config: `services` parse + each validation rule (reserved name, duplicate
  port, non-service engine, vLLM-0.90 footgun, watchdog-required).
- Engine: `_deploy_service` reconcile — start missing, stop removed, leave a
  matching one running, restart a changed one (digest).
- Watchdog: idle aggregation — activity on any one probe keeps the instance up;
  idle only when all are quiet; back-compat read of the singular keys.
- A single-model `gpu.yaml` still produces exactly one `model` endpoint and the
  old watchdog config shape semantics (regression guard for the anti-goal).

## Left to the builder

- Exact on-wire shape of the extended watchdog config (fold the primary into the
  probe list, or keep singular keys for the primary and add a list for the rest)
  — either works; pick the one that keeps `agent_body.py` smallest and the
  adopt-time back-compat simplest.
- Exact CLI flag spelling (`--endpoint` vs `--service`) and the status layout.
- Whether the primary, when it is itself `hf`/`custom`, is represented inside
  the same services set or kept separate in the deploy reconcile — an internal
  structuring choice with no user-visible effect.
