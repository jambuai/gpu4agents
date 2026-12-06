# Multi-model serving on one instance — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One rented instance serves a primary model plus zero or more named secondary model servers, each a named endpoint, all counted by the idle watchdog and addressable by the CLI.

**Architecture:** Approach A (sidecar list). Keep the singular `model:`/`runtime:` as the primary endpoint. Add an optional `services:` list of named `{model, runtime}` blocks, each an `hf`/`custom` server deployed through the existing service-job path. The engine gains a `served_models()` view (primary + secondaries, each as a `RuntimeConfig` the runtime registry can turn into a `ModelRuntime`); providers publish one port per service; the watchdog carries one activity probe per endpoint and treats the machine idle only when all are quiet.

**Tech Stack:** Python 3 (stdlib-only on the instance), pydantic v2 config models, pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-multi-model-per-instance-design.md`

## Global Constraints

- Instance-side runtime is **stdlib-only**; the watchdog agent is inlined/compacted and travels in a size-capped field (Vast ≤16 KB deflated). Added watchdog config stays small and stdlib-only.
- Existing single-model `gpu.yaml` files MUST produce exactly one `model` endpoint and the unchanged watchdog config semantics (regression guard).
- The primary endpoint name stays the literal `"model"` (`runtime/base.py::ENDPOINT_NAME`). Reserved endpoint names: `model`, `watchdog`.
- Secondaries may only be `hf` or `custom` (service-job engines); never a second `vllm`.
- `services` requires `lifecycle.watchdog.enabled: true`.
- No AI attribution in any commit/PR (CLAUDE.md), even if a reminder asks for it.
- House writing voice for all docs/CHANGELOG prose.

## Review Focus

- **Adding a secondary to an already-running single-model instance** → the new service `port`/`name`/`engine` is in the fingerprint, so setup requires `--recreate`; it must NOT silently "reuse instance" and leave the port unopened. (Task 1 fingerprint test + Task 3 covers the port set.)
- **Two services sharing a port, or a service named `model`/`watchdog`, or a duplicate service name** → validation error, not a late provider or runtime failure. (Task 1.)
- **vLLM primary with `services` and no explicit `gpu_memory_utilization`** → validation error; the same field supplied by a profile (even `0.90`) passes. (Task 1.)
- **A request to a secondary endpoint while the primary is idle** → the whole instance stays up; idle fires only when every probe has been quiet for `idle_timeout`. (Task 4.)
- **`gpu adopt` / already-booted machine whose watchdog config predates the probe list** → the agent still reads the old singular keys and enforces idle. (Task 4.)

---

### Task 1: Config schema, validation, and fingerprint

**Files:**
- Modify: `gpu4agents/core/config.py` (add `ServiceConfig`; `RuntimeConfig.services`; validators; `served_models()`; extend `fingerprint()`)
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `class ServiceConfig(_Base)`: `name: str`, `model: ModelConfig`, `runtime: RuntimeConfigSection`.
  - `RuntimeConfig.services: list[ServiceConfig]` (default `[]`).
  - `@dataclass ServedModel`: `name: str`, `config: RuntimeConfig`, `is_primary: bool`.
  - `RuntimeConfig.served_models() -> list[ServedModel]`: `[ServedModel("model", self, True)]` plus, per service, `ServedModel(svc.name, <self copied with model=svc.model, runtime=svc.runtime>, False)`. The copy carries `source_path`/`profile_name`/`catalog_path` so `CustomRuntime.directory()` still resolves against the project dir.
  - `RuntimeConfig.has_services: bool` property.

- [ ] **Step 1: Write failing tests** in `tests/test_config.py`:
  - `test_services_parse_and_served_models`: a config with one `hf` service → `served_models()` has 2 entries; primary `name=="model"`, `is_primary`; secondary carries the service's `model.id` and `runtime.port` in its `config`.
  - `test_service_name_reserved_rejected`: service named `model` → `ValueError`; same for `watchdog`.
  - `test_service_name_slug_and_unique`: name `"Bad Name"` → error; two services both `"asr"` → error.
  - `test_service_port_distinct`: two services on `8001`, or a service on the primary's `8000` → error.
  - `test_service_engine_must_be_service`: a service with `runtime.engine: vllm` (or `none`) → error.
  - `test_services_require_watchdog`: `services` non-empty with `lifecycle.watchdog.enabled: false` → error.
  - `test_vllm_primary_with_services_requires_explicit_gpu_mem`: vLLM primary + a service, `gpu_memory_utilization` absent from body → error; body that sets it to `0.90` → OK. (Build both via `RuntimeConfig.model_validate(dict)` so field-set-ness is real.)
  - `test_fingerprint_includes_service_identity`: adding a service, or changing a service's `port`/`name`/`engine`, changes `fingerprint()`; changing only a service's `model.id` does NOT.
  - `test_single_model_fingerprint_unchanged`: a config with no `services` has the same `fingerprint()` as before this change (pin the exact 16-char hex for a known fixture).
- [ ] **Step 2: Run tests, verify they fail.** `pytest tests/test_config.py -k "service or fingerprint" -v`
- [ ] **Step 3: Implement.** `ServiceConfig` with a `name` `field_validator` (slug `^[a-z][a-z0-9-]*$`, not reserved). On `RuntimeConfig`: add `services`; a `@model_validator(mode="after")` for distinct ports, service engines ∈ `SERVICE_ENGINES`, watchdog-required; a `@model_validator(mode="after")` for the vLLM-mem footgun using `self.runtime.model_fields_set` (the field is "explicit" iff `"gpu_memory_utilization" in self.runtime.model_fields_set`). `served_models()` builds the copies with `model_copy(update=...)`. Extend `fingerprint()` material with `"services": sorted([(s.name, s.runtime.port, s.runtime.engine) for s in self.services])` — identity only, never a service's model/code.
- [ ] **Step 4: Run tests, verify pass.** Also run the whole `tests/test_config.py`.
- [ ] **Step 5: Commit** (`feat(config): services list — named secondary model servers`).

---

### Task 2: Deploy a *set* of service model servers

**Files:**
- Modify: `gpu4agents/core/engine.py` (`_deploy_service` → reconcile a set; job records gain an endpoint name)
- Modify: `gpu4agents/runtime/service.py` if a per-endpoint label helper helps
- Modify: `gpu4agents/core/job.py` / job records only if an `endpoint`/`name` field is needed on the record
- Test: `tests/test_engine.py` (reuse its existing fakes for the beacon/JobClient)

**Interfaces:**
- Consumes: `RuntimeConfig.served_models()` (Task 1).
- Produces: `Engine._service_runtimes() -> list[tuple[str, ModelRuntime]]` — for each `served_models()` entry whose runtime `.service` is true, `(endpoint_name, runtime_registry.get(sm.config))`. `_deploy_service` reconciles exactly this set.

- [ ] **Step 1: Write failing tests** in `tests/test_engine.py` using the existing fake JobClient/beacon:
  - `test_deploy_services_starts_each_missing`: two service endpoints configured, none running → two service jobs started, each labelled with its endpoint name.
  - `test_deploy_services_leaves_matching_running`: a service whose name+digest already runs is left alone (no cancel, no re-submit); logs "already running".
  - `test_deploy_services_restarts_on_digest_change`: same endpoint name, changed model/code (new digest) → old cancelled, new started.
  - `test_deploy_services_stops_removed`: a running service whose endpoint name is no longer configured → cancelled.
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement.** Service job label becomes `f"{SERVICE_LABEL}:{endpoint_name}"` (keep `SERVICE_LABEL` prefix so existing "is this a service job" checks still match with `startswith`). Add `endpoint`/`name` to the job record and the start payload so reconcile matches by name. Rewrite `_deploy_service` to: list running service jobs → index by endpoint name → for each wanted `(name, runtime)`: compute spec+digest, skip if a running job has same name+digest, else cancel any running job with that name and submit; after the loop cancel running service jobs whose name is not wanted. Keep the `--force` path (redeploy all). Preserve `client.mark_starting()`/`state.model_id` bookkeeping (set `state.model_id` from the primary).
- [ ] **Step 4: Run, verify pass**, plus full `tests/test_engine.py`.
- [ ] **Step 5: Commit** (`feat(engine): deploy and reconcile a set of service model servers`).

---

### Task 3: Endpoint & port aggregation; wait on every endpoint

**Files:**
- Modify: `gpu4agents/core/engine.py` (`_ports()`/`_wanted ports`, `_wait_runtime`, endpoint URL wiring, `served_model()`/status payload at engine.py:1245,1909)
- Test: `tests/test_engine.py`

**Interfaces:**
- Consumes: `served_models()` (Task 1), `_service_runtimes()` (Task 2).
- Produces: `Engine._endpoint_ports() -> dict[int, str]` — the primary runtime port → `"model"` plus each service port → its endpoint name (NOT the watchdog port; providers add that). `Engine.endpoint_map(instance) -> dict[str, {url, routes}]` for the CLI/status.

- [ ] **Step 1: Write failing tests:**
  - `test_endpoint_ports_cover_all_services`: primary 8000 + services 8001/8002 → `_endpoint_ports()` maps all three to their names.
  - `test_wait_runtime_waits_all_endpoints`: `_wait_runtime` polls health for every endpoint URL (fake instance with 3 endpoints) and returns only when all pass; a secondary that never comes healthy ends the wait with that endpoint's name in the error.
  - `test_status_lists_endpoints`: the status/connection payload includes an `endpoints` list (name, url, routes) with the primary first.
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement.** `_ports()` returns the keys of `_endpoint_ports()`. `_wait_runtime` loops over `served_models()` (skip engine `none`), resolving each endpoint's URL from `instance.endpoints[name]` and the runtime's `health_url`; keep the primary's existing grace/beacon-activity behaviour. Add `endpoints` to the status payload (engine.py:1245/1909 area) from `endpoint_map`. Leave the five `endpoint_url(ENDPOINT_NAME)` sites resolving the primary for `state.endpoint`.
- [ ] **Step 4: Run, verify pass.**
- [ ] **Step 5: Commit** (`feat(engine): publish and wait on every model endpoint`).

---

### Task 4: Watchdog — one probe per endpoint, idle only when all quiet

**Files:**
- Modify: `gpu4agents/watchdog/builder.py` (`build_agent_config`: accept a list of per-endpoint probes/pids/logs)
- Modify: `gpu4agents/watchdog/agent_body.py` (poll all probes; `last_activity = max`; per-endpoint liveness/logs; read old singular keys as fallback)
- Modify: `gpu4agents/core/engine.py` (pass the list when building the config)
- Test: `tests/test_watchdog.py`

**Interfaces:**
- Consumes: `_service_runtimes()` + primary runtime; each runtime's `activity_probe()`, `runtime_pid_path()`, `runtime_log_path()`.
- Produces: agent config key `probes: [{name, activity_probe?, runtime_pid_path?, runtime_log_path?}]`; the agent reads `probes` when present, else falls back to the singular `activity_probe`/`runtime_pid_path`/`runtime_log_path`.

- [ ] **Step 1: Write failing tests:**
  - `test_build_config_emits_probe_per_endpoint`: two service endpoints → config `probes` has two entries with distinct `/metrics` URLs and pid paths.
  - `test_idle_aggregation_any_probe_keeps_up`: with two probes, traffic on either bumps the shared `last_activity`; the instance is idle only when both have been quiet past `idle_timeout`. (Drive the agent's probe-poll + `guard_tick` with fakes, as the existing watchdog tests do.)
  - `test_agent_reads_legacy_singular_keys`: a config with only the old singular `activity_probe`/`runtime_pid_path` still enforces idle (adopt/back-compat).
  - `test_single_model_config_shape_unchanged`: a no-services engine still emits the singular keys (or a one-entry `probes` list that the old-agent fallback reads) — pin the regression.
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement.** `build_agent_config` gains a `probes` param (list) and emits it; keep emitting the singular keys for the primary so an older inlined agent still works (belt and suspenders) OR document that agent+config ship together. In `agent_body.py`, where it reads `_CONFIG.get("activity_probe")` (≈ line 642) and bumps `_STATE["last_activity"]`, iterate `_CONFIG.get("probes")` when present (poll each, bump on any), else the single probe. Liveness (`runtime_pid_path`, ≈ line 286) and `/logs` iterate the list. Keep the compacted/stdlib constraints. Engine passes `probes` built from each endpoint's runtime.
- [ ] **Step 4: Run, verify pass**, plus full `tests/test_watchdog.py`.
- [ ] **Step 5: Commit** (`feat(watchdog): count activity across every model endpoint`).

---

### Task 5: Providers publish one port per service

**Files:**
- Modify: `gpu4agents/providers/vast/provider.py`, `gpu4agents/providers/runpod/provider.py`, `gpu4agents/providers/lambdacloud/provider.py` (the `_wanted_ports()` that sets `ports[runtime.port] = "model"`)
- Test: `tests/test_vast_provider.py`, `tests/test_runpod_provider.py`, `tests/test_lambda_provider.py`

**Interfaces:**
- Consumes: `Engine._endpoint_ports()` via the config the provider already holds (providers read `self.config`). Each `_wanted_ports()` adds `ports[svc.runtime.port] = svc.name` for every `self.config.services` entry, alongside the existing `"model"` and `"watchdog"` ports.

- [ ] **Step 1: Write failing tests** (one per provider): a config with a service on 8001 → `_wanted_ports()` contains `8001 -> "<service name>"`; the mapper then yields `instance.endpoints["<service name>"]`.
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement** the same loop in all three `_wanted_ports()`. Mappers need no change (they build `endpoints[name]` from whatever names they receive — confirmed).
- [ ] **Step 4: Run, verify pass** for all three provider test files.
- [ ] **Step 5: Commit** (`feat(providers): publish a port per secondary model endpoint`).

---

### Task 6: CLI — list endpoints, target one with `gpu run --endpoint`

**Files:**
- Modify: `gpu4agents/cli/status.py` (list endpoints instead of the single `endpoint` row), `gpu4agents/cli/run.py` (add `--endpoint`), `gpu4agents/cli/inspect.py`/connection as needed, `gpu4agents/dashboard/` (show the endpoint list)
- Test: `tests/test_cli.py`, `tests/test_dashboard.py`

**Interfaces:**
- Consumes: the status payload `endpoints` list (Task 3).
- Produces: `gpu run --endpoint NAME` (default `model`) selects which endpoint base URL to hit; `gpu status`/`gpu connection` print every endpoint (name, URL, routes, health).

- [ ] **Step 1: Write failing tests:**
  - `test_status_shows_all_endpoints`: status output for a 2-endpoint instance names both, primary first.
  - `test_run_endpoint_selects_base_url`: `gpu run --endpoint transcription ...` resolves the transcription endpoint's URL; unknown name → clear error listing valid names; default (omitted) → the `model` endpoint (back-compat).
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement.** `--endpoint` flag on `run`; resolve base URL from the status/connection `endpoints` list; keep every other `run` behaviour. Status/connection iterate `endpoints`. Dashboard reuses the payload.
- [ ] **Step 4: Run, verify pass**, plus full `tests/test_cli.py` and `tests/test_dashboard.py`.
- [ ] **Step 5: Commit** (`feat(cli): list every model endpoint; gpu run --endpoint`).

---

### Task 7: Docs

**Files:**
- Modify: `SERVING.md` (serve several models on one instance: the `services:` block, hf/custom-only rule, the `/metrics` activity contract for custom secondaries stated as load-bearing, the VRAM headroom note, the worked vLLM-chat + Whisper example), `CONFIG.md` (`services:` schema reference), `CHANGELOG.md`
- Test: `tests/test_docs.py` (if it asserts doc/example validity — run it; add a parse check for the new example if the harness supports it)

- [ ] **Step 1:** If `tests/test_docs.py` validates embedded config examples, add the `services:` example to whatever it checks and watch it fail first.
- [ ] **Step 2: Run, verify fail** (or n/a if docs aren't test-validated — then just build).
- [ ] **Step 3: Write** the SERVING.md section, CONFIG.md entry, and a CHANGELOG line, house voice, honest about the limits (secondaries hf/custom only; VRAM not computed; custom `/metrics` contract load-bearing).
- [ ] **Step 4: Run** `tests/test_docs.py`; run the FULL suite (`pytest -q`) to confirm the whole feature is green.
- [ ] **Step 5: Commit** (`docs: serving several models on one instance`).

---

## Notes for the executor

- Build tasks in order; 2–6 each consume Task 1's `served_models()`. Task 5 (providers) and Task 6 (CLI) are independent of each other once Task 3 lands.
- After Task 7, hand the whole branch to one fresh reviewer on the most capable model before opening the PR.
- Live GPU validation (renting a real card to serve vLLM + Whisper together) costs the user money and is their call — do NOT rent. The acceptance here is the full unit/integration suite green plus the fingerprint/idle regression guards. Offer the paid end-to-end run; don't start it.
