# Changelog

All notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.33.0] - 2026-12-22

### Added
- **`gpu recommend --write` applies the sizing it computes to gpu.yaml in one step.** Until now a recommendation was something to read and copy by hand. `--write` sets the runtime section — context length, `max_num_seqs` for a hybrid, MTP speculative decoding when the model ships the weights, and FP8 when the recommendation needed it to clear the throughput floor — and keeps a `.bak` backup. It is the explicit opt-in: setup never quietly turns on FP8 (which trades accuracy for speed), but MTP, a win with no quality cost when the model has the weights, is written automatically. Every other key in the file, including the sections other Jambu Lab tools own, is preserved as data.
- **`gpu benchmark` measures the endpoint's real throughput on the card you rented.** `gpu recommend` prints a memory-bound *estimate* of tokens per second; this is the measured number to hold it against — end-to-end (output tokens over wall time, so it includes prefill and the network hop), the mean of each request's own rate so one slow request is not hidden by fast ones. `gpu setup --benchmark` runs it once after the model is ready. Each request spends a little of the running machine's paid time, so it is opt-in, never automatic.
- **`gpu status` shows live serving load.** When the machine is serving, status now reports how many requests are running and waiting, read from the metrics the watchdog already scrapes — so you can tell a busy model from an idle one at a glance. (The raw KV-cache fill percentage is parsed when a watchdog reports it, but is not yet scraped by default: adding it to the size-capped boot script would eat the deliberate safety margin, so it waits for a dedicated pass.)
- **`gpu setup` warns before renting a hybrid model with no `max_num_seqs`.** A hybrid (Mamba/linear-attention) model keeps a fixed per-sequence state sized for `max_num_seqs`; left at vLLM's large default, that state alone can exceed VRAM and the server dies on boot — after the machine is rented and billing. Setup now inspects the model first (best-effort: a failed inspection never blocks a legitimate setup) and, when it sees a hybrid with `max_num_seqs` unset, says so and points at `gpu recommend --write` before the rent goes through.

## [0.32.0] - 2026-12-22

### Added
- **`gpu keepalive` holds a running machine open while an orchestrated mission goes quiet, so the idle watchdog stops destroying the GPU out from under background work.** A mission reaches the model endpoint in bursts: between them the agents think, dispatch executors and wait on each other, and nothing hits the endpoint. When that gap ran past the 15-minute idle timeout, the watchdog read it as "nobody is using this" and shut the machine down mid-mission. A keepalive lease is a heartbeated workload, so it reuses the same machinery a `gpu run` uses to hold a machine: while the lease is alive the watchdog counts the machine as busy and does not idle-shut-down. `gpu spawn-claude --role orchestrator` now takes a lease for the whole mission automatically and releases it when the mission ends (best-effort: if there is no project or no machine up, the mission still runs). `gpu keepalive --for 30m` is the manual form. The lease is deliberately *not* a lock: the hard caps still win over it, so `max_lifetime` and the session budget end the machine on time even under an active lease, and a cap-hit still surfaces to the mission as a failed endpoint, not a silent hang. `gpu status` already shows "N active workload(s) hold the instance open"; `gpu eta` now says "held by N active workload(s); idle shutdown is deferred until they finish" where the shutdown countdown would otherwise be, and its JSON gains `held_workloads`.

## [0.31.0] - 2026-12-22

### Added
- **`gpu recommend` now tells you when a throughput floor it can't meet at the default dtype is reachable with FP8 (and MTP), and prints the vLLM args to get there.** Decode is memory-bound, so FP8 weights (one byte per parameter instead of two) roughly double the estimate. When `--min-throughput` misses at bf16 but an FP8 estimate on a fitting, FP8-capable card (native FP8 needs compute capability ≥ 8.9 — Ada/Hopper/Blackwell) would clear it, `gpu recommend` reports "reachable with FP8" and the card, instead of a flat "no offer meets". If the model ships MTP (multi-token-prediction) weights it adds MTP speculative decoding to the suggested args (`speculative_config method=mtp`). Measured on an H200 NVL, `Qwensploit-V2-27B` runs ~71 tok/s at bf16 (below a 100 floor) and 125–148 tok/s single-stream with FP8+MTP — so the floor the tool used to call impossible is reachable. The printed tok/s stays a memory-bound estimate to confirm with a benchmark; the FP8 path is offered only when you have not pinned `--quant`.

## [0.30.1] - 2026-12-22

### Fixed
- **`gpu recommend` no longer over-sizes the KV cache for a hybrid (Mamba/linear-attention) model, which was reporting a false "no fit".** A hybrid like Qwen3.5 interleaves full-attention and linear-attention layers — only the full-attention layers hold a KV cache that grows with context; the linear/Mamba layers keep a fixed-size state. `gpu recommend` counted every layer as full attention, so `Qwensploit-V2-27B` at 204800 context with 4 agents was sized at 302 GB and rejected, when it runs on a single 140 GB H200 NVL with FP8. It now reads the full-attention layer count from the model config (`layer_types`, else `full_attention_interval`) and sizes the KV cache from that — 16 of 64 layers for Qwen3.5 — so the card is reported as fitting. For a hybrid whose pattern it cannot read, and for a dense sliding-window model like Gemma3 (whose config also lists `full_attention` layers but whose sliding layers still hold a KV cache), it stays conservative and counts every layer. The estimate covers weights and the attention KV cache; a hybrid's linear/Mamba layers also hold a fixed per-sequence state that is not counted, so keep headroom. `gpu recommend` prints a `max_num_seqs` to set for a hybrid (at least the requested concurrency, no higher than needed) since vLLM's 1024 default overruns the Mamba cache at long context — confirm the cache fits with a real boot. The JSON gains `kv_layers` and `recommended_max_num_seqs`.

## [0.30.0] - 2026-12-22

### Added
- **`gpu recommend` now sizes by decode speed, not only by whether the weights fit.** A card can fit a model and still decode too slowly to use. `gpu recommend` estimates single-stream tok/s for each offer from the card's memory bandwidth and the model's *active* parameters, prints it next to the chosen card, and takes `--min-throughput <tok/s>` to skip a card that fits but is too slow (picking the cheapest one that clears the floor, and explaining the fastest available when none does). Decode is memory-bound, so a mixture-of-experts model moves only its active weights per token: `gpu recommend` reads the MoE routing from the model config and estimates the active count (`--active-params-billions` takes your exact count instead, e.g. `3` for a 30B-A3B). The MoE estimate is deliberately conservative and can understate speed by up to ~3x on a model with many experts. The tok/s figure is a per-stream, memory-bound ceiling — a starting point to confirm with a real benchmark, not a guarantee.

## [0.29.0] - 2026-12-22

### Added
- **`gpu spawn-claude --role orchestrator` runs a mission that dispatches its own executors, bounded in code.** An orchestrator that runs a mission by dispatching `gpu spawn-claude` executors needs to know how to plan, decompose, dispatch, verify and escalate — and it must not spawn an endless, expensive tree. The doctrine ships in the package (`gpu4agents/agent/roles/orchestrator.md`) and is injected with `--append-system-prompt`, so the instructions do not depend on the operator pasting them. `--role orchestrator` grants the session the one tool it needs to dispatch, and the tree is capped in code: at most two spawn levels (an executor cannot spawn, a session cannot nest an orchestrator), at most 3 executors at once and 10 per mission (tracked in a per-mission file under `$GPU_HOME`), and a $20 mission budget split into per-executor `--max-budget-usd` shares. Executors inherit the orchestrator's endpoint, `--timeout` kills an overrunning child, and the doctrine forbids escalating permissions or routing around a refusal. `gpu agent role <name>` prints a role's prompt (or lists the roles) for a programmatic orchestrator; `--role` reads `roles/<name>.md`, so more roles are a file away.

## [0.28.0] - 2026-12-22

### Added
- **`gpu spawn-claude` delegates a task to a headless Anthropic Claude from inside a `gpu claude` session.** A `gpu claude` session execs `claude` with `ANTHROPIC_BASE_URL`, `ANTHROPIC_MODEL` and a placeholder token in its environment, so a `claude -p` launched from within it inherits them and hits the local model — changing the child's directory does not clear them. `gpu spawn-claude` strips that wiring when it detects a `gpu claude` session (and leaves your own Anthropic env alone otherwise), scrubs gpu and provider secrets (provider keys, signed-proxy keys, HF token, the GPU endpoint's key), and stops a checked-out repo steering the child — it loads only user settings (`--setting-sources user`, since a repo's `settings.local.json` env outranks a `--settings` flag), pins `ANTHROPIC_BASE_URL` with `--settings`, and refuses a repo's `.mcp.json` (`--strict-mcp-config`). It runs against the machine's own Anthropic login (OAuth or `ANTHROPIC_API_KEY`); `--base-url` points it at a different endpoint. `--permission-mode` is always explicit and defaults to `default` (which denies edits in headless mode — the command says so); the prompt is passed after `--`; it exits with the child's code and prints, every run, that it spends your Anthropic account's quota or credit.

## [0.27.1] - 2026-12-22

### Fixed
- **`gpu eta` now flags a boot that overruns its estimate instead of sitting at "99%, 0s left" forever.** A real RTX 3090 boot stuck 19 minutes on a slow image pull (estimate ~10 min) kept reporting "almost ready". The payload gains `overdue: true` once elapsed passes the estimate, and past ~2x the `next` action says a slow host is likely and points at `gpu destroy` then `gpu setup` to try another offer; the human line reads "over estimate" rather than a false "~0s left".
- **`gpu eta`'s `next` no longer points at a command that fails for the phase.** During `provisioning`/`booting` there is no container and no watchdog yet, so `gpu logs --source onstart`/`provider` errored; those phases now point at `gpu eta`/`gpu wait --ready`, and `gpu logs` is suggested only from `downloading_weights` on, where the watchdog answers.
- **`gpu setup --no-wait` stops telling you to run `gpu claude` before the machine is up.** While the machine is still booting (no endpoint yet) it now points at `gpu wait --ready` (or `gpu eta`) first.

## [0.27.0] - 2026-12-22

### Added
- **`gpu eta`, `gpu wait` and the `gpu_eta` MCP tool report boot progress without blocking.** A first `gpu setup` takes 5-15 minutes; until now the only way to follow it was to hold the call open or re-poll `gpu status` and read the tea leaves (whose ready state reads as `IDLE`, not `ready`). `gpu --json eta` gives a stable payload — `phase` (provisioning, booting, downloading_weights, loading_model, ready), `ready`, `failed`, `reason`, `eta_s`, `progress` and a `next` action — so a script or agent polls one shape instead of guessing. Readiness is a real health probe of the model endpoint, not the launcher process being up (that is alive the whole time the weights download), so it works with the watchdog disabled and never reports ready before the server answers. A setup that failed and was cleaned up is reported as `failed` with its reason, not as "no machine". `gpu wait --ready` polls until ready (exit 0), the boot fails (exit 1), or `--timeout` passes (exit 3), and returns at once on a stopped or absent machine instead of hanging. The estimate is the median of this project's past boots for the same model and kind — a cold boot and a one-minute restart are estimated apart — recorded only for a boot `gpu` actually waited through and only when plausible; the first of a kind uses a fixed estimate. A stopped machine's old address is never probed (it may have been reassigned), and a host that dies mid-setup is not called a permanent failure while the setup can still retry. Pairs with `gpu setup --no-wait` for a vLLM/llama model (its server comes up on its own); for an hf/custom model or any configured service, whose server is deployed during setup, `--no-wait` is refused with a clear message rather than leaving the machine idle. `gpu eta` tolerates a setup holding the store lock.

## [0.26.4] - 2026-12-22

### Fixed
- **Editing the cost cap, idle timeout, max lifetime or auto-stop/destroy flags in gpu.yaml now reaches a machine that is already running.** The watchdog enforces these on its own, and none is part of the instance fingerprint, so `gpu setup` reuses the machine without recreating it. Until now nothing told the watchdog about the edit: `gpu setup` returned `ready` in a few seconds, `gpu status` showed the new value locally, and the watchdog kept the old one — a user who raised the cap on purpose was cut off early, and a user who lowered it to be safe kept billing past the figure they chose, with nothing warning them. `Beacon.identify()` sent only the instance id and hourly price; it now also carries a `policy` object, which the watchdog's already-existing `/identify` merge applies. `ensure_ready` — the common path for reuse, restart from stopped, and bring-up for a run, a job or a queue pool — diffs the policy computed from the current gpu.yaml against what the watchdog holds and pushes only the differences before the runtime wait, so the new policy is in force even if that wait later fails. Each change is recorded as a `policy_synced` event with its old and new value, on both the client and the machine. The push rides the same token-authenticated route every other control call uses, so only a holder of the watchdog token can loosen a guard.

### Added
- **`gpu status` flags policy drift between gpu.yaml and the running machine.** When the local policy and the watchdog's disagree, the report names each field and both values (`max_session_cost_usd: local 10.0, machine 5.0`) instead of printing two policy blocks that silently disagree. The drift is in the `--json` payload too (`policy_drift`), so an agent reading `gpu_status` sees it.
- **`gpu policy sync` (and the `gpu_policy_sync` MCP tool) push gpu.yaml policy edits to the watchdog without re-running setup.** Both reconcile the live machine's cost cap, idle timeout, lifetime and auto-stop/destroy flags, report which fields changed and whether the change makes the watchdog stop the machine now, and exit non-zero when a running machine could not be reached. A tightened value can trigger an immediate shutdown, so the MCP tool is marked destructive.

## [0.26.3] - 2026-12-20

- The gateway forwards a model's reasoning as it arrives, as Anthropic thinking
  blocks. It held all of it until the end, so a reasoning model looked hung.

## [0.26.2] - 2026-12-19

- The gateway forwards a streamed answer as it arrives. It was gathering 64 KB
  first, so Claude Code showed nothing until the whole reply was done.

## [0.26.1] - 2026-12-19

- The boot script indents the watchdog with one space per level. A GGUF model
  with a long repository name had put it 2 bytes over Vast's 16384-byte limit,
  so nothing could be rented.

## [0.26.0] - 2026-12-18

### Changed
- **The dashboard's control actions now honour each target project's own `dashboard.control_enabled`, not just the dashboard's launch directory.** Before, `gpu dashboard` decided whether mutating actions were allowed from the `control_enabled` flag of the directory it started in, and could then rent/stop/destroy/lock or switch the provider on any project the host knows — so a project that set `dashboard.control_enabled: false` in its own gpu.yaml was still mutable from a dashboard started elsewhere. Now every control action reads the target project's own flag and refuses with HTTP 403 when it is false (the status page still shows the project, read-only), and `/api/state` lists only projects that are actually controllable under `controllable`, so the page offers no button that would be refused. A dashboard whose own project is control-enabled is unaffected for that project.

### Added
- **`GPU_GATEWAY_SPAWN=never` makes `gpu claude` fail closed when no multiplexer gateway is listening, instead of starting one.** By default (`auto`, unchanged) `gpu claude` spawns a detached `gpu gateway start` when nothing is up. On a host where a systemd unit owns the gateway, a momentarily-down unit would be replaced by that ad-hoc process, which then fights the unit when `Restart=always` brings it back. With `GPU_GATEWAY_SPAWN=never` the command exits 12 and tells the operator to start the unit (`systemctl --user start jambu-gpu-gateway.service`, or `gpu gateway start`) rather than racing it.

## [0.25.0] - 2026-12-17

### Changed
- **Reconciled two parallel development lines into one release.** The 0.17–0.24 line (gateway multiplexer, multi-account hardening, the reasoning-field fallback and `gpu forget`) and the `main` line (provider switch, the dashboard providers panel, multi-model-per-instance serving, and the hf-install and onstart-size fixes) had drifted a full version apart. 0.25.0 is the first release that carries both; every section from 0.16.0 up ships together here.
- **`dashboard.control_enabled` now defaults to `true`** (was `false`): rent/stop/destroy/lock, connecting a provider and switching providers are available from `gpu dashboard` out of the box, not only after an extra `gpu.yaml` edit. The existing safety rails are unchanged and still apply either way — a non-loopback bind still needs a token, and every mutating action still needs `confirm: true` in its own request. Set `dashboard.control_enabled: false` in gpu.yaml to go back to read-only.

## [0.24.0] - 2026-12-17

### Added
- **`gpu forget <dir>` unregisters a project from the account registry.** `gpu ls` and `gpu sweep` read `~/.gpu/projects.json` to tell a tracked machine from an orphan; until now only `gpu setup` wrote to it and nothing removed an entry, so a destroyed or deleted project lingered there. `gpu forget` takes one or more project directories (or `gpu.yaml` paths) and drops them, resolving the path even when the directory is gone. `--gone` prunes every registered project whose `gpu.yaml` no longer exists in one shot. A project whose machine is still live is refused unless `--force`, because forgetting it turns the machine into an orphan the sweep then stops and destroys on its own policy.

### Changed
- **`gpu gateway install` and `gpu gateway uninstall` remove legacy per-project gateway units.** The 0.20-era model wrote one `jambu-gpu-gateway-<slug>.service` per project, each `Restart=always` running `gateway start`. Left behind after the move to one per-user multiplexer, a stray one would bind `127.0.0.1:18090` and fight the real daemon. Both commands now delete every `jambu-gpu-gateway-<slug>.service` (and its enable symlinks), leaving the single `jambu-gpu-gateway.service` in place, and report what they removed.

### Fixed
- **The gateway's 503 error body was not valid JSON.** It was built with an f-string and `{message!r}`; `repr` emits single-quoted strings, which JSON rejects, so a reason without a single quote (for example ``no endpoint; run `gpu setup` first``) came back unparseable — and the client (Claude Code) parses this body when an endpoint dies mid-run. It is now built with `json.dumps`, covered by a test that a 503 body parses even when the reason contains backticks.

### Documentation
- The `gateway/service.py` docstring and `docs/RUNBOOK.md` described the retired per-project gateway unit and a per-project `gateway.listen`. Both now describe the one-per-user multiplexer and setting the port with `gpu gateway start --listen`.

## [0.23.0] - 2026-12-17

### Fixed
- **`gpu claude` returned an empty answer from a reasoning-by-default model.** When vLLM serves a model with a reasoning parser (Qwen3, DeepSeek and the like, thinking on by default), it splits the output into `reasoning_content` and `content`, and `content` can come back empty while the whole answer sits in `reasoning_content`. The anthropic-openai gateway adapter read only `content`, so the agent got `""`. The adapter now falls back to `reasoning_content` (or `reasoning`) whenever the translated response would otherwise be empty — no text and no tool call. A response that has real content, or a legitimate tool-call turn with empty content, is untouched: reasoning is the thinking, not the answer, there. This holds on both the non-streaming and the streaming path. Found on a live run with `runtime.reasoning: off` as the prior workaround; that workaround is no longer needed.

## [0.22.0] - 2026-12-17

### Added
- **`GPU_CREDENTIALS=env-only` resolves credentials from the environment only.** By default a key is looked up in the environment, then a project `.env`, then `~/.gpu/credentials`. On a host that runs several provider accounts and passes each key per call, that silent file fallback can let a stray `.env` stand in for a key that should have been supplied. In env-only mode no file is read: a missing key fails (exit 5) instead of being quietly filled in. Default behavior is unchanged.
- **An account fingerprint guards `status`, `stop` and `destroy` (exit 13).** `gpu setup` now records the provider account that created a machine (its account id). Before a lifecycle command acts, it checks the current key's account against that record; on a mismatch it raises `account mismatch` (exit 13) instead of marking a machine that may still be billing on the other account as destroyed. This matters because a provider answers "no such instance" to a key from a different account exactly as it does for a destroyed one (confirmed against Vast.ai: a foreign instance id returns `200 {"instances": null}`, never a 404). When a provider cannot report an account id, or the ids match (a key rotation keeps the same account), the check stays out of the way. Coverage today: the account id is verified live on Vast.ai; RunPod reads it from GraphQL `myself.id` but is shipped live-unverified; Lambda Cloud exposes no account id, so the guard does not apply there — until RunPod is confirmed on a live account, treat the exit-13 protection as Vast-only.

### Changed
- **`gpu claude` refuses a gateway it does not recognize.** The gateway now says what it is on `HEAD /` (`X-Gpu4agents-Gateway: multiplex` for a >=0.22 multiplexer, `single` for a legacy single-project daemon). A pre-0.22 daemon left running on the port routes every request to one project's machine, so `gpu claude` would have served this project from another project's GPU. It now restarts a stale daemon that is its own, and refuses a foreign one (exit 12) rather than route blind; `gpu gateway status` reports the kind.
- **The provider key no longer reaches the `claude` child or the gateway daemon.** Neither does any provider work — the gateway forwards to an already-resolved endpoint — so `VAST_API_KEY`/`RUNPOD_API_KEY`/`LAMBDA_API_KEY` (and `__profile` variants) are stripped from the environment both are given. On a multi-account host a leaked key is a leaked account.
- **`gpu sweep` leaves another account's machines alone.** A machine whose recorded account does not match the key the sweep resolved is reported as `account_mismatch` and never acted on. A host that passes keys per call should know a file-key sweep timer only reconciles the account its file key resolves to; the docs now say so.

### Removed
- **Dead `lifecycle.watchdog.credential_env` config field.** It was declared but never read; the on-instance watchdog takes its self-destroy credential from the key injected at setup (the renting account's). It was undocumented and defaulted to unset, so removing it has no effect for anyone who never set it. Because `gpu.yaml` rejects unknown keys, a config that explicitly set `lifecycle.watchdog.credential_env:` must drop that line or it will fail to load.

## [0.21.0] - 2026-12-17

### Changed
- **One gateway daemon now serves every project on one port, instead of one gateway per project.** 0.20.0 gave each project its own gateway on its own loopback port, so running Claude Code against three projects meant three processes and three ports to track — and those per-project ports were the thing that kept colliding. The gateway is now a single per-user daemon on `127.0.0.1:18090` (change it with `gpu gateway start --listen host:port`, saved in `$GPU_HOME/gateway.json`). Claude Code reaches a project's model at `http://127.0.0.1:18090/<project>`; the daemon strips the `/<project>` prefix, looks that project up in the registry, applies its adapter, and forwards to its machine. `gpu claude` points `ANTHROPIC_BASE_URL` at the project's route and starts the daemon if it is not already up. `gpu gateway stop`, `status`, `install` and `uninstall` act on the one daemon; `status` lists every project route and where it points. The cost: this replaces the 0.20.0 per-project model outright — `gpu init --claude` no longer writes a per-project `listen:`, the `--gateway-listen` flag is gone, and a `listen:` left in an old `gpu.yaml` is ignored for routing.
- **`gpu destroy` no longer stops a gateway.** 0.20.0 had destroy stop the project's gateway so it could not outlive the machine. With one shared daemon that would cut off every other project, so destroy leaves it running: the destroyed project's route reads no endpoint and answers 503 until `gpu setup` rents a new machine.

### Fixed
- **A HuggingFace 401 with a token set now blames the token, not the model.** `gpu inspect-model` and `gpu recommend` answered every 401/403 with "gated or private — set HF_TOKEN", even when HF_TOKEN was already set and the real problem was an invalid or expired token. The message now splits on whether a token was sent: with a token, it says the token is invalid, expired, or lacks access and to fix or drop `HF_TOKEN`; without one, it still points at `HF_TOKEN`.

## [0.20.0] - 2026-12-17

### Added
- **`gpu init --claude` gives each project its own gateway port instead of a fixed `127.0.0.1:18090`.** Two projects on one host both defaulted to 18090, so the second gateway could not bind and `gpu claude` ended up talking to the first project's model. `init --claude` now picks a free loopback port and writes it into that project's `gpu.yaml`, so the port travels with the project and two of them never collide; `--gateway-listen host:port` pins a specific one. A `gpu.yaml` written before this keeps whatever `listen:` it already has.
- **`gpu gateway stop` ends the gateway `gpu claude` started.** `gpu claude` launches the gateway detached and nothing stopped it, so it outlived the session still pointing at a machine that might be gone. `gateway start` now records its pid in `.gpu/gateway.pid`; `gateway stop` reads it, ends the process (SIGTERM, then SIGKILL if it must), and clears the file. A stale pidfile from a crashed gateway reads as not running and is cleaned up. A gateway installed as a systemd unit is respawned by systemd — `gateway stop` says so and points at `gpu gateway uninstall`.
- **`gpu gateway status` reports the running gateway's `pid`** (null when none is up), so a host app reads where the gateway is and whether it is running from one `--json` call instead of guessing.

### Fixed
- **`gpu destroy` stops the project's gateway so it cannot outlive the machine.** The gateway follows the rented machine; once the machine is destroyed, a gateway left running points at nothing. Destroy now stops it and reports the outcome under `gateway` in the `--json` result. It is best effort and runs after the machine is already down: a gateway that will not die never blocks the destroy nor keeps a machine billing, and its failure is reported rather than raised.
- **`gpu claude` writes its own notices to stderr, so `--output-format stream-json` is not corrupted.** The "starting gateway on ..." line and the adapter-mismatch warning went to stdout before `gpu claude` exec'd Claude Code, which broke a headless `gpu claude -p --input-format stream-json --output-format stream-json` pipe whose stdout is the JSON stream. Both go to stderr now; stdout belongs entirely to the exec'd Claude Code.

## [0.19.0] - 2026-12-15

### Fixed
- **A setup that times out while the model is still downloading now moves to another host instead of failing.** Two Qwen2.5-7B setups in a row on RTX 3090 hosts behind one slow site never finished the ~15 GB weight download inside the 10-minute startup timeout: vLLM logged "Initializing model took 2.4 s" and then stalled, and the whole setup died on that host. A health check that runs out the clock while the server process is still alive (not crashed) is now a host failure, so the setup rents a different machine within `compute.host_attempts` — and because that host failed, the next attempt prefers a new host. A model server that actually dies is still a plain startup error (exit 11): the same config would fail on every machine.
- **A model's own download floor survives `provider.min_inet_down_mbps: 0`.** The Vast search already asks for a downlink fast enough to pull the weights in a few minutes, taking the higher of the configured floor (500 Mbps by default) and the one the model's size implies. Setting the Vast option to 0 used to drop both, so a 15 GB model could land on a slow-pipe host; it now waives only the default floor and keeps the size-derived one. The floor applies on the first search, on every retry, and on the `setup --offer` path (all go through the same offer query).
- **A created instance is never left billing with no local record.** On Vast, `setup()` creates the contract — which starts the bill — and then reads it back for its address. If that read failed right after the create (a provider API hiccup), the exception escaped and the engine never persisted the instance, leaving a machine billing that `gpu destroy` could not see. The read-back failure is now caught: setup returns the contract it already holds (id, GPU, price from the offer), the engine persists it at once, and the machine is destroyable. A create whose own call never returns a contract id is still reconciled by `gpu ls` / `gpu sweep`.

## [0.18.0] - 2026-12-15

### Fixed
- **`gpu recommend` and `gpu inspect-model` no longer fail on a HuggingFace 429.** A shared IP — an office, a CI runner, a phone on carrier NAT — hits HuggingFace's anonymous rate limit, and a single 429 on the model's metadata or its `config.json` used to abort sizing. The two reads now retry a rate-limit or a transient 5xx a few times with backoff (honoring `Retry-After`), cache every good document under `~/.gpu/cache/hf`, and serve from that cache when a later fetch is throttled. A persistent 429 with nothing cached now says it is a rate limit and to set `HF_TOKEN` or retry, instead of a bare status code. Setting `HF_TOKEN` (or `gpu login --hf`) still avoids the limit outright.

## [0.17.0] - 2026-12-14

### Added
- **`gpu recommend` sizes a card for how an agent runs the model — context length times concurrent agents — not for the weights alone.** The VRAM a served model needs is weights plus KV cache plus headroom, and the KV cache grows with the context window and with the number of agents sharing one server, so a 7B model at 32k context across 4 agents needs well past its ~15 GB of weights. The command reads the model's config from Hugging Face, computes the floor, and returns the cheapest offer that clears it — or, when nothing fits under the budget, the reason, the nearest larger card, and what to drop. `--json` returns `weights_gb`, `kv_cache_gb`, `vram_needed_gb`, `fits`, `offer`, `reason`, `suggestions` and `nearest_offer`. A model whose weight dtype the card does not declare is sized once you pass `--quant`.
- **`runtime.max_num_seqs` is a first-class setting**, passed as vLLM's `--max-num-seqs` and llama.cpp's `--parallel`, so how many requests a server runs at once is part of the config, not an engine default. `gpu recommend` reads it as the agent count when sizing the KV cache.
- **`gpu --json providers ls`** lists each provider with `name`, `required_credentials` and `connected`, so a host app can pass the right credential environment variables to the `gpu` subprocess without hardcoding vendor names. It is the same output as `gpu providers`.

## [0.16.0] - 2026-12-06

### Added
- **`gpu dashboard`'s control mode gets a "⚙ providers" panel: connect a provider's API key and switch which one a project uses from the page, not only the CLI.** Pastes a key once (piped straight to `gpu login --provider <name> --stdin` on the host, never carried in a URL, a log line, or the page's own state — the dashboard's `/api/state` already keeps every secret out) and switches a controllable project to any connected provider with a confirm dialog, same safety rails as `gpu providers switch` (refuses while that project's current provider still has a live instance). New routes: `GET /api/providers` (status, control-gated like `/api/offers`) and `POST /api/account/login` (account-wide, no project — credentials aren't a per-project thing); `switch-provider` joins the existing per-project control actions.
- **`gpu providers switch <name>` moves gpu.yaml to another connected provider in one command, instead of a hand YAML edit.** Checks the target has credentials first (pointing at `gpu login --provider <name>` if not) and refuses while the current provider still has a live instance (nothing but `none`/`stopped`/`destroyed`/`failed`) — switching providers never moves a running machine, so that instance needs `gpu destroy`/`gpu stop` first, or `--force` to switch anyway and clean it up by hand later. `--profile` sets `provider.profile` in the same edit. The config was already provider-agnostic (`provider.name` is the only provider-specific field most projects have); this just makes using that fact a single command.
- **`gpu providers offers` compares matching capacity and price across every connected provider at once**, instead of one provider at a time. Reads the same `compute.gpu` requirements the selected provider already uses and asks every other provider with working credentials the same question; a provider with none, or that doesn't support pricing queries, is listed as skipped rather than silently dropped. Informational — pin a price with the regular `gpu offers` on whichever provider you land on, since an id here isn't guaranteed to mean the same card on another provider.
- **`gpu` serves more than one model on a single rented instance, each a named endpoint, all counted by the idle watchdog.** A `services:` list adds secondary `hf`/`custom` servers next to the primary — the real case is a vLLM chat or code model and a Whisper transcription server sharing one card. The watchdog now reads one activity probe per endpoint and stops the machine only when every endpoint has been idle for `idle_timeout`, so a long transcription is no longer cut short because the chat endpoint was quiet. `gpu status` and `gpu connection` list every endpoint with its URL and routes, and `gpu run --endpoint <name>` points a workload's `OPENAI_BASE_URL` at one of them. A secondary must be `hf` or `custom` (a second vLLM is not supported); a service's name, port and engine are part of the machine's identity, so adding or removing one needs `gpu setup --recreate`, while changing a service's model or code redeploys it in place. A vLLM primary now must set `runtime.gpu_memory_utilization` explicitly when it runs alongside services, to leave VRAM for them.
- `compute.min_ram_gb` filters Vast offers by host RAM (other providers ignore it). A model loaded through the CPU (diffusers offload) is killed on a small host.

### Fixed
- **A single timeout on a watchdog read no longer fails a whole setup.** Right after boot a provider's port proxy can drop one request; with `services:` the setup makes several reads (job list, runner check) and one `timed out` ended it, destroying a machine that was seconds from ready. While a deploy runs, a watchdog GET is tried up to three times, two seconds apart (everywhere else it stays one try, so a dead watchdog is still noticed fast); a write (a job submit) is never repeated, so a server cannot start twice.
- **The `hf` server gives the CUDA cache back after each request.** One SDXL image left 14.6 GB reserved on a 24 GB card, so a video server sharing the card (via `services:`) ran out of memory with 32 MB free. A request now ends with `torch.cuda.empty_cache()`.
- **A secondary service that dies fails the setup at once.** Waiting for a `services:` endpoint only watched its health URL, so a server killed for memory (host RAM too small) billed out the whole startup timeout (25 minutes) before failing. The wait now sees the service's job end and reports the last lines of its own log.
- **`gpu setup` could refuse a `services` config on Vast with "the boot script is ... over Vast's 16384-byte onstart limit", even for a single small secondary.** Two sources of dead weight in the onstart script: the per-endpoint `probes` list (added for services) carried the primary's activity probe a second time, duplicating the already-present singular `activity_probe` the agent only reads as a fallback when `probes` is absent — the two were always sent together, never one or the other. And `VAST_API_BASE` was always sent in the watchdog's env, byte for byte identical to the default the remote action script already falls back to on its own when the var is absent. Neither carried new information; both still cost real bytes in a 16 KB-capped field. Fixed (confirmed on a real config, chat model + Whisper service): 16451 → 16336 bytes, 48 bytes to spare instead of 67 over.
- **Same onstart-size cap, found 11 bytes short of it on a real run.** `created_at` was baked in at `time.time()`'s full microsecond precision, six digits that only ever feed whole-second policy math (`idle_timeout_s`, `max_lifetime_s`) and don't compress. Rounded to the second.
- **An `hf`/`custom` service could fail to install with "No module named pip", even though its default image (`pytorch/pytorch`) has one.** The container's image is picked for the *primary* engine, not for services — a primary on a lean image (llama.cpp's `server-cuda`, which was never built with a usable Python) leaves any hf service on that same box with a `python3` that has no pip, so `pip install transformers ...` failed before touching a single package. `install.sh` now bootstraps pip itself (`ensurepip`, then `apt`, then `get-pip.py`) when the one it finds can't `import pip`. Clearing that surfaced two more gaps on the same non-`pytorch/pytorch` image: nothing asked pip for `torch` itself when there was none to pin as a constraint (transformers would install with no backend to run a model on), and Ubuntu's PEP 668 "externally-managed-environment" refused the install outright until pip's `--break-system-packages` was added — feature-detected first, since an older or conda pip doesn't recognize the flag.

### Docs
- Running a model past its native context: vLLM needs both `max_position_embeddings` and `rope_scaling` in `hf_overrides` before it accepts a longer `context_length`. Added to `docs/CHOOSING_A_MODEL.md`, with the Qwen2.5-7B-Instruct-1M start failure seen on an RTX 3090.

## [0.15.4] - 2026-12-01

### Added
- **`gpu` serves a thinking model with vLLM's reasoning parser, so its chain of thought stops leaking into every answer.** A reasoning model streams its thinking and then its answer; without `--reasoning-parser` vLLM leaves both in `message.content`, so an OpenAI client and Claude Code (through the gateway) both see a `</think>` block in front of the answer. `runtime.reasoning` now defaults to `auto`: for a recognized thinking model (Qwen3.x point-releases such as Qwensploit, DeepSeek-R1, QwQ, dash-versioned Qwen3) it passes the matching parser, so `content` comes back clean and tool calling still works. Override with `runtime.reasoning_parser`, or turn it off with `runtime.reasoning: off`. Confirmed on Qwensploit-V2-27B: with `deepseek_r1`, Claude Code's answers and the OpenAI `content` are clean and the Write tool still fires.

## [0.15.3] - 2026-12-01

### Fixed
- **The `anthropic-openai` gateway folds mid-conversation system turns into the leading system message, so Claude Code no longer 400s mid-session.** Claude Code sends system rules not only up front but as `role:"system"` turns inside the conversation ("mid-conversation system turns", e.g. "ToolSearch is no longer available"). The adapter passed a string one straight through as an OpenAI system message at a non-zero index, and a strict chat template (Qwen3.x and others) rejects that with `400 System message must be at the beginning`; a block-list one was silently demoted to a user turn. Every system turn, string or block list, now folds into the single leading system message the backend expects.

## [0.15.2] - 2026-12-01

### Fixed
- **`gpu init --claude` normalizes reasoning effort so Claude Code does not 400.** Claude Code asks for effort `high`; self-hosted thinking models (Qwen3.x and others) accept `xhigh/medium/low` and reject `high`. The written gateway now maps `high` to `xhigh` and drops any level the model does not list.
- **`gpu init` sizes the GPU for a vLLM model from its weights.** It wrote the 24 GB default for every chat model, so `gpu setup` on a 27B (needs ~74 GB) would rent a card it cannot boot on. It now reads the weight size from the model card, the same floor `gpu inspect-model` prints.

## [0.15.1] - 2026-12-01

### Added
- **`gpu login --hf`** saves a Hugging Face token in `~/.gpu/credentials` after checking it with Hugging Face, and `gpu login --check` shows whether one is there. Gated models no longer need an `export`.
- **`gpu setup` says what the model server is doing.** Every 15 s it prints the last line of the server's log (download, `torch.compile`, CUDA graphs) instead of "still starting".

### Fixed
- **A failed setup keeps the server's log.** The machine was destroyed with its log, so `gpu logs` had nothing to read; the log is now saved to `.gpu/logs/setup-failure-<id>.log` and its last lines printed before the cleanup.
- `gpu claude -p "..." --permission-mode ...` passes options through to `claude` (it rejected `-p`), and needs no Claude account: it sends a placeholder credential the gateway drops.
- A wrong Vast.ai key says the key was rejected, not `object not found: GET /users/current/`.
- `gpu setup` on a project made with `--claude` ends with `next: gpu claude`; `gpu init` asks for `gpu login` only when no account is connected; the low-balance warning prints dollars.

## [0.15.0] - 2026-12-01

### Added
- **`gpu claude`: Claude Code on your own model, in one command.** It reads `gpu.yaml`, starts the gateway if it is not listening, and launches `claude` with the base URL, the model for every alias, the context window (`runtime.context_length`) and an output cap that fits in it. Arguments after `gpu claude` go to `claude`. Guide: [docs/CLAUDE_CODE.md](docs/CLAUDE_CODE.md); step by step: [docs/RUNBOOK.md](docs/RUNBOOK.md).
- **`gpu init --claude`** writes a project `gpu claude` can use as is: a gateway on `127.0.0.1:18090` with the `anthropic-openai` adapter, `tool_calling: auto` and a 32k window (the default 16k does not hold Claude Code's own prompt and tools).
- **`runtime.engine: llama`**: GGUF models on `llama-server`, under the same lifecycle as vLLM (health, the watchdog's activity probe, per-machine key).
- **Gateway adapter `anthropic-openai`**: Anthropic `/v1/messages` in, OpenAI `/v1/chat/completions` out, and the answer back, streaming and tool calls included. Any OpenAI-only backend can now serve Claude Code.
- `gpu init` also writes a project skeleton: `CLAUDE.md`, `scripts/` and `work/`.
- **Setup picks hosts that can download the model fast, and llama.cpp gets its weights over 32 connections.** In the lab's own setups on Vast, a 27B model took a median of 9.3 minutes to serve and a 26.6 GB GGUF 17 minutes, nearly all of it downloading weights. A benchmark on two rented hosts (2026-11-21, [benchmarks/fetch-rate](benchmarks/fetch-rate/)) found two causes:
  - The host's link, for everything. The same 55.6 GB took 494 s on an 864 Mbps host and 52 s on an 8 Gbps one. For `vllm` and `llama`, `setup` now raises Vast's `min_inet_down_mbps` so the weights can arrive in about 90 s (up to 5000 Mbps). That day it did not change the cheapest 80 GB offer.
  - llama.cpp's single connection. Its `-hf` download ran at 119 MB/s on the fast host. With `runtime.fetch: auto`, the watchdog now downloads a llama model's GGUF, and its vision projector when the repo has one, over 32 connections before the server starts (446 MB/s on the same host), and starts `llama-server -m`. A host that downloads slower than `health.fetch_min_mbps` (200) for `health.fetch_slow_timeout` (2m) is replaced like a stalled image pull. If the fetcher cannot help, the server downloads as before.
  - vLLM keeps its own download: `huggingface_hub` with `hf_xet` reached 1065 MB/s on the fast host, more than the fetcher's 439. `runtime.fetch: watchdog` forces the fetcher, `server` turns it off.
  - `gpu setup` notices the model server is up within 2 s (`health.interval` default 2s, was 60s clamped to 30s).
  - New events: `weights_fetch_started`, `weights_fetch_ended` (with `mb_per_s`).
- **`lifecycle.park`: the machine waits for you, if you pay for its disk.** With `park: 6h`, an idle machine stops and keeps its disk instead of being destroyed, and the next `gpu setup` restarts it with the weights already there. A restart measured 41 s; a cold setup of a 27B model took a median of 557 s in our logs. If the parked machine is not running within 2 minutes (on Vast.ai its GPU may have been rented by someone else), setup destroys it and rents a new one, and records `park_restart_failed`. The disk bills while parked (about $0.27 for 6 h for 120 GB on Vast.ai at today's median storage price), and only the sweep timer removes it when `park` runs out, so `gpu validate` warns when the timer is not installed. Off by default: nothing bills after a session unless you turn it on.
- **`gpu gateway`: a managed local endpoint that follows the machine.** Provisioning a model is only half the job - you still have to reach it, and the rented machine's `base_url` changes every time it is re-rented. `gpu gateway start` runs a loopback endpoint (127.0.0.1) that forwards to the current instance, re-reading the endpoint from state so it keeps working across stop/restart. `gpu gateway install` writes a systemd user service (`Type=simple`, `Restart=always`, boot-safe via linger) so the gateway owns its own lifecycle instead of being a hand-run script. Pluggable adapters shape the request per client: `openai`, `anthropic` (drops the client's own credential so a claude.ai OAuth token never reaches the rented machine, injects the instance key, renames the model to the served one) and `none` (transparent), plus a `gateway.plugin` escape hatch mirroring provider plugins. The `anthropic` adapter also normalizes reasoning effort across `reasoning_effort`, `reasoning.effort` and `output_config.effort`, mapping to what the served model accepts, so a client that spells an effort level differently no longer 400s. New `gateway:` section in gpu.yaml; off by default.
- **`gpu dashboard`: a read-only control-plane web UI.** Provisioning and a stable endpoint still leave you driving the CLI (or an agent) for every look — what is running, what it costs, is it idle, is the proxy healthy, why did that request fail. `gpu dashboard start` runs a loopback web page (sibling to `gpu gateway`) that shows every GPU, proxy and service this host can see — model, cost, idle, state, reachability — from each project's `.gpu/state.json`. A background watch probes each endpoint on an interval and keeps a short rolling window, so a transient fault (a slow connect, a 5xx burst, an `Errno 110` connection timeout) is visible the moment it happens. `gpu dashboard install` writes a systemd user service (`Type=simple`, `Restart=always`, boot-safe via linger), like the gateway. Read-only by default — no route mutates anything; bound to 127.0.0.1, and a non-loopback bind requires a token so the fleet is never served open (reach it over Tailscale/SSH). **Optional control** (`dashboard.control_enabled`, off by default) turns it into a live console: it **reconciles local state against the provider's live instance list** so a ghost (a project whose `state.json` still names a destroyed machine) is marked gone instead of shown running; it lists **offers and rents** a GPU, fetches **logs**, and **stops / destroys / locks** any project this host manages — each action targeting that project's own directory via the `gpu` CLI (so every provider works), behind the token **and** an explicit confirm. Enabling control means the service shells `gpu setup/stop/destroy` and so needs provider credentials. New `dashboard:` section in gpu.yaml; off by default.

### Fixed
- **`compute.gpu.name_filter` finds the card on Vast.ai when cheaper cards exist.** The filter was applied to the 24 cheapest offers the search returned, so `name_filter: A100` found nothing whenever 24 cheaper cards were on offer (on 2026-11-21 there were 119 offers that matched, 9 of them A100s, and none among the cheapest 24). With a name filter, the search now asks for up to 1000 offers before filtering.
- **On Vast.ai, the quoted price now includes the disk.** The offer search did not tell Vast how much disk the machine gets, so Vast priced every offer with a few GB. `gpu offers`, the budget check and the price cap on a pinned quote all missed the disk: an A100 SXM4 quoted at $1.078/h rented at $1.275/h with `disk_gb: 150`. The search now sends `disk_gb`, and the price it shows is the price the machine bills.
- **A machine found gone long after it ended no longer bills until the moment someone noticed.** The reconcile closed the session's cost at "now", so a project left without a provider key for two days reported $65 for a machine Vast billed 1.4 h ($1.62). The state now keeps `last_seen` (the last time the provider confirmed the machine) and bills until the first lifecycle rule that came due after it, or until `last_seen`; `state_reconciled` carries `cost_if_ran_until_now_usd` as the worst case.
- **The inferred reason for a vanished machine is the first rule that came due, not whichever rule applies today.** Replaying the rules as of "now" blamed `max_lifetime` for a machine that the idle rule had ended 54 hours earlier. `instance_destroyed` now records what was observed (`reason: unknown`, `by: unknown`) and the inference apart (`likely_reason`, `likely_by`, `due_at`, `inferred: true`).
- **`gpu status` says when it could not ask the provider.** It showed the cached `ready` and a frozen cost as if current; it now prints a red `STALE` line, and `--json` has `reconciled: false`, `stale_reason` and `last_seen`.

### Documentation
- **Engineering dossier** ([docs/engineering/dossier.md](docs/engineering/dossier.md)): how each part works (providers, setup and serving, the watchdog and cost caps, jobs and the queue, the agent surfaces), the design decisions, what failed and what changed, the known limits, and where to start reading the code. Every statement cites the lines of code that back it, at a pinned commit. It is linked from the README, the docs site and `llms.txt`.
- **The docs now say what the code does where the dossier found they did not.**
  - CONFIG.md: `max_lifetime` counts from the session start, so a restart gets a new lease; `max_session_cost_usd` applies only after `/identify` delivers the price and not to pool machines; `health.interval` is clamped to 30 s; `trust_remote_code`, `served_name` and `dtype` say which engines honour them; `ssh_counts_as_activity` is marked as having no effect.
  - README and the docs site: changing `model.id` swaps the model in place only with `hf` and `custom`; `vllm` and `llama` need `gpu setup --recreate`.
  - QUEUE.md: a failed health check sends a job back to the queue only when the job also exited non-zero, not by timeout.
  - JOBS.md: documents `max_cost_usd` and `min_vram_gb` in `gpujob.yaml` (queue preflight only).
  - ADDING_A_PROVIDER.md and PROVIDERS.md: what happens when an adapter returns no watchdog spec, where published ports come from, and how narrow the provider-name test is.
  - The skill: Vast.ai, RunPod and Lambda are all built in, and `gpu_run` returns the command's own exit code in a normal result.
  - Docstrings and help text: the watchdog's route list, the gateway and dashboard services (Linux only), the dashboard's control mode, `gpu providers`, and the gateway plugin path.

## [0.14.0] - 2026-11-12

### Added
- **Queue mode** for applications that send jobs over the day. A `queue:` section in `gpu.yaml` turns it on; a project without one behaves exactly as 0.13.0. Full guide: [QUEUE.md](QUEUE.md).
  - `gpu queue submit | status | ls | cancel | retry | pull | pause | resume | drain | audit | stats | run | install-service`, a Python API (`gpu4agents.queue.api`) and the MCP tools `gpu_queue_submit`, `gpu_queue_status`, `gpu_queue_cancel`, `gpu_queue_pull` and `gpu_queue_control`. Every control action is recorded with who did it.
  - A **coordinator** (`gpu queue run`) opens machines when the oldest queued job has waited `scale_up_after`, within `max_machines` and `max_usd_per_hour`, checks each machine's health, runs jobs back to back on a warm machine, and retires machines that have nothing to do. A second coordinator waits as a standby.
  - **Retries**: a job whose machine vanished, went silent or failed its health check runs again on another machine, up to `max_attempts`, then fails with every attempt's reason. A retried attempt finds the earlier attempt's outputs in `$JAMBU_PREVIOUS_OUTPUT_DIR`.
  - **Deadlines instead of lifetimes**: the coordinator moves each machine's deadline in its own watchdog (`POST /deadline`) to cover the job it took. With the coordinator dead, the pool drains to zero by itself.
  - **Preflight** per job (`timeout`, and the new optional `max_cost_usd` and `min_vram_gb` in `gpujob.yaml`), or your own `module:function`.
  - **Backends**: `local` (SQLite) and `redis` (Redis 5 or newer, one node), and outputs to a local directory or S3, each checked against a sha256 manifest. Others plug in through [the contract](docs/QUEUE_BACKENDS.md); `QueueBackendContract` is the suite a backend runs. Addresses and keys come from `GPU_QUEUE_URL`, `GPU_OUTPUTS_URL` and `AWS_*` in the environment or `~/.gpu/credentials`, never `gpu.yaml`. `redis` and `boto3` are optional extras (`queue-redis`, `queue-s3`).
  - **An auditor** (`gpu queue audit`) checks eight invariants (I1 to I8) and repairs what is safe; events, metrics and alert thresholds are in QUEUE.md.
- `gpu sweep` and the sweep timer cover pool machines, so a dead coordinator still ends in a destroy with finished jobs' outputs saved, and a pool machine is never taken for an orphan.
- Acceptance guarantees 24 to 31, one for each thing queue mode must never do (docs/ACCEPTANCE.md).

### Notes
- Set `queue.namespace` when you use Redis: without it the keyspace follows the config fingerprint and changes when the runtime part of `gpu.yaml` changes.
- After a takeover by a coordinator whose pool is different, a job on a machine it cannot see waits until that attempt's deadline plus a grace before it runs again.
- Redis Cluster is not supported.

## [0.13.0] - 2026-11-11

The first real, filmed use of 0.12.0 (an agent making images with SDXL and running a CUDA benchmark) found these. Each is fixed and tested.

### Fixed
- **A machine stopped by hand no longer bills forever without a word.** The agent ended its session with `gpu stop`; on Vast.ai that keeps billing the disk, and with no sweep timer installed nothing would ever destroy it.
  - `gpu stop` and the MCP `gpu_stop` say so: `still_billing`, the disk's cost per day, and whether the sweep timer will remove it after `stopped_ttl`.
  - Every `gpu` command, in any directory, warns about a registered machine left stopped and billing. It reads state files only, so it costs no API call.
  - `gpu agent install` asks once to install the sweep timer (`--sweep-timer` / `--no-sweep-timer`). The timer is the only thing that enforces `stopped_ttl` on a stopped machine.
  - The skill now says to destroy once the work is done and the results are home, the same choice the watchdog makes. Stop only when the user will be back soon or keeps the disk on purpose.
- **The card the user approved is the one rented.** The agent quoted an RTX 3060 at about $0.08/h and got an RTX 2060 at $0.094/h when the quoted offer was taken. `gpu offers` remembers what it showed, and `gpu setup --offer ID` (MCP `gpu_setup(offer_id)`) rents only that card at no more than that price, host retries included, or nothing. Every setup reports `rented`, `quoted` and `matches_quote`, and warns when they differ.
- **A project is never kept where it will be lost.** The agent kept `gpu.yaml` in its session scratchpad; the next session saw the machine as an orphan it could not use. `gpu init` refuses a temporary or scratchpad folder (`--allow-temp` overrides), and the skill puts the project at the root of the user's repository.
- **A machine that vanished leaves a reason.** The log said only "instance missing at provider". Now the reconcile replays the project's rules on what it last knew and records `instance_destroyed reason=idle_timeout by=watchdog inferred=true` when they called for it, or `likely_reason: unknown` when they did not. `gpu setup` also fetches the watchdog's own events as soon as the machine is ready.

### Added
- `gpu adopt <instance-id>` (MCP `gpu_adopt`) takes over an orphan this account owns. On Vast.ai the boot script the provider kept gives back its watchdog token and model key, so `gpu setup` reuses it when gpu.yaml matches; otherwise it can still be destroyed from there. The provider key in that script is never read back.
- `gpu offers --for <minutes on an RTX 4090>` (MCP `for_minutes_on_4090`) ranks offers by the estimated cost of the whole job, not the price per hour.
- Image models are sized for their peak: `gpu init` gives SDXL 16 GB and FLUX 24 GB, and `gpu validate` warns below that (a 12 GB card ran out of memory with SDXL at 1344x768). `gpu.models.yaml` has `sdxl-base`, `flux-dev` and `flux-schnell` profiles.

### Changed
- The skill and the MCP instructions: size for the peak with 1.5 to 2 times headroom; stop a server before a job that shares its card; compare offers per job; say that `idle_timeout` is 15 minutes by default and the user's to change; the only credentials check is `gpu login --check`, never listing environment variables or a secret store, never another provider's key.

## [0.12.0] - 2026-11-07

### Fixed
- **A job's results are no longer deleted before anyone downloaded them.** 0.11.0 made an idle Vast.ai machine be destroyed, and with it the outputs of a job run with `--detach` that nobody had pulled yet, or the checkpoints of a job cut off by `max_lifetime`. Now:
  - On the machine, the job runner knows which outputs were downloaded after their job ended. While any are not, a shutdown that would delete them becomes a stop that keeps the disk. Where no stop keeps the disk (Lambda, a RunPod pod without a volume), an idle machine waits up to 2 hours for the download.
  - `gpu sweep` and `gpu guard` download finished jobs' results into `gpu-outputs/<job id>/` on their own, and before any automatic destroy. A stopped machine that still holds results (and bills its disk) is started, emptied and destroyed. With `gpu sweep --install-timer`, results reach your computer within minutes, with nobody at the keyboard.
  - `gpu job pull` works on a stopped machine: it starts it, downloads, and puts it back.
  - `gpu destroy` (and the MCP `gpu_destroy`) downloads the results first, and refuses when it cannot; `--discard-outputs` (`discard_outputs=true`) deletes them.
  - `gpu status` lists the jobs whose results are only on the machine (`job_outputs_unsaved`).
- `gpu job run` refuses a job whose `timeout` is longer than `lifecycle.max_lifetime` before anything runs, instead of letting the machine shut down mid-job, and warns when the machine will shut down before a job without a timeout could finish.

## [0.11.0] - 2026-11-06

### Changed
- **Where a stopped machine still bills storage, the guard destroys it instead of stopping it.** That is Vast.ai, and a RunPod pod with a volume. A stopped Vast.ai machine kept billing its disk (an 80 GB disk is about $2.30 a day), and nothing on a stopped machine can remove it: `lifecycle.stopped_ttl` was enforced only by `gpu guard` or `gpu sweep` on your computer, which on a Mac never ran on its own. This applies to idle, `max_lifetime` and the budget. The next `gpu setup` rents a new machine and downloads the model again (a few minutes instead of about one). `lifecycle.keep_disk: true` restores the old behavior for those who want the fast restart and accept the storage bill.

### Added
- `gpu sweep --install-timer` on macOS writes a LaunchAgent (`~/Library/LaunchAgents/ai.jambu.gpu-sweep.plist`) that runs the sweep every 5 minutes and at login, so `stopped_ttl` and orphan cleanup work on a Mac too. Linux keeps the systemd user timer.

### Fixed
- When the CLI's "model is up" signal did not reach the watchdog (after a restart, for instance), the idle clock did not start until the startup grace (about 45 minutes) ran out. A machine left idle could bill for over an hour instead of `idle_timeout`. The watchdog now ends the startup by itself as soon as the model server answers on the machine.

## [0.10.1] - 2026-11-06

### Fixed
- A dropped connection while vLLM downloads the model no longer costs the machine. vLLM dies on such an error, and gpu used to destroy the host, rent another and pull the image again; three in a row ended the setup. Now the model server is restarted on the same machine, up to 4 times with a growing pause, and the download resumes from the files already on disk. Only a network that keeps failing counts as a host failure.
- On hosts where the container sees many CPUs but may start few processes (a low `pids.max`), thread pools sized to the visible cores (the Hugging Face downloader, OpenMP, torch) failed to start and crashed the download or the server. The model server now runs with those pools capped to the CPU quota on such hosts, as Vast.ai's own images do. Values you set yourself are kept.

### Changed
- The vLLM launcher travels compressed in the boot script, which is close to Vast.ai's 16 KB limit.

## [0.10.0] - 2026-11-06

### Added
- **RunPod and Lambda are built in**, next to Vast.ai. `gpu login` lists all three, with the steps for each in plain words, and saves the one you pick; `gpu init` then writes it into `gpu.yaml` (`--provider` still overrides). The watchdog, budgets, `gpu ls`, `gpu sweep` and the MCP tools work the same on each.
  - RunPod (`RUNPOD_API_KEY`) uses the REST API v2. A pod runs the model image with gpu's boot script; the model and watchdog are reached through RunPod's HTTPS proxy. Without a volume (`provider.options.volume_gb`, default 0) a stopped pod costs nothing. RunPod's API has no spot pods, and gpu does not SSH into pods: run code on the GPU with `gpu job`.
  - Lambda (`LAMBDA_API_KEY`) rents whole VMs. gpu runs the model image on the VM with Docker, registers its own SSH key (kept in `$GPU_HOME/ssh/`) and creates a firewall ruleset per region for the model and watchdog ports. Lambda cannot stop a machine, so where another provider would stop, gpu and the watchdog terminate it. Instance types have a fixed GPU count (1, 2, 4 or 8).
- RunPod and Lambda report a GPU's model but not its architecture, so gpu looks it up (`providers/gpus.py`) and skips cards too old for the model image, as it already did on Vast.ai.

### Changed
- `gpu init` without `--provider` uses the provider `gpu login` connected, instead of always Vast.ai.
- `health.pull_stall_timeout` applies only to providers that report the image pull moving while a machine boots (the new `boot_progress` capability; Vast.ai does). On the others, a long pull is waited out until `health.boot_timeout`, instead of being taken for a stall after ten quiet minutes.
- The website and docs: a table of how the three providers differ, at `/docs#providers`, and the adapter examples now use a provider that is not built in.

## [0.9.2] - 2026-11-06

### Changed
- `gpu login` starts by showing the providers you can use: Vast.ai, ready out of the box, or "another provider I already use", which hands the job to your agent (it writes the adapter). For Vast.ai it then lists the steps in plain words, from creating the account and adding credit to copying the key, before the hidden prompt. `--provider`, `--stdin` and a project's `gpu.yaml` skip the menu, as before.
- The messages a user sees when no account is connected, from `gpu login --check`, the installer, the skill and `install.md`, no longer assume a technical reader.

### Fixed
- Oh My Zsh's git plugin, on by default, defines `gpu` as an alias for `git push upstream`, and an alias wins over the command, in a terminal and in an agent's shell. The installer now detects a `gpu` alias in zsh and bash and removes it for new shells, in a marked block at the end of `~/.zshrc` or `~/.bashrc` (`--keep-gpu-alias` leaves it). The command is also installed as `gpu4agents`, which no alias takes, and the skill tells the agent to check `type gpu` first and use `command gpu` when it is an alias.

### Added
- Provider adapters can describe their own first-time walk-through for `gpu login`: `tagline`, `signup_url` and `setup_steps`.

## [0.9.1] - 2026-11-04

### Changed
- The config file is `gpu.yaml`, and the model catalog is `gpu.models.yaml`. `gpu init` writes `gpu.yaml`, and the docs, the skill and the website use the new names.

### Upgrading
- A project with a `jambu.yaml` or `jambu.models.yaml` keeps working: both names are still read, after the new ones. Renaming the file is enough to move over. In a directory that has a `jambu.yaml`, `gpu init` stops and asks you to rename it, or writes a `gpu.yaml` beside it with `--force`.

## [0.9.0] - 2026-11-04

### Added
- **Serve any Hugging Face model.** `gpu init --model <repo>` reads the Hugging Face model card and picks the server: chat and vision-language models stay on vLLM; every other task runs on gpu's own OpenAI-compatible server (`runtime.engine: hf`): `/v1/embeddings`, `/v1/images/generations`, `/v1/audio/transcriptions` and `/translations`, `/v1/audio/speech`, and `/v1/pipeline` for any other transformers pipeline. `model.task` records which; `--engine` and `--task` override the card, and `runtime.packages` adds pip packages a model needs.
- `runtime.engine: custom`: a model server the agent writes. `gpu init --engine custom` scaffolds `server/server.py` and `server/gpujob.yaml`; gpu uploads and runs it like the built-in one. [`SERVING.md`](SERVING.md), served at `gpu4agents.jambu.ai/serving.md`, is the contract.
- Both run as *service jobs* on the job runner: deployed after boot, so changing the model or the server's code and running `gpu setup` swaps the server on the same machine instead of renting a new one. `gpu redeploy` restarts it.
- Requests to these servers count as activity through their `/metrics`, so a machine in use stays up and an unused one stops after `idle_timeout`. A server that dies while loading ends `gpu setup` with its log, and `gpu logs` shows it.
- `gpu env --format json`, `gpu setup --json` and the MCP connection now include `engine`, `task` and `routes`. `gpu_init` takes `engine` and `task` and reports what it chose.
- `GPU_NO_MODEL_CARD=1` makes `gpu init` skip reading the model card (offline).

## [0.8.0] - 2026-11-04

### Added
- **Jobs: your own code on the GPU.** `gpu job run` packs a directory, uploads it to the rented machine, runs a shell command there, streams the log and downloads whatever the job wrote to `$JAMBU_OUTPUT_DIR` into `gpu-outputs/<job id>/`. Use it for anything that needs CUDA and is not a request to a served model: training or fine-tuning, image, audio or video models, batches, benchmarks. `gpu job status | logs -f | pull | cancel | ls` follow it.
- A running job counts as work: the watchdog on the machine heartbeats it, so the machine stays up with no laptop connected and becomes idle when the job ends. `max_lifetime` and the session budget still apply. Jobs survive a watchdog respawn; their exit code is written by the job's own shell.
- `gpujob.yaml` next to the code declares `run`, `setup`, `env`, `timeout`, `exclude` and `label`. `.git`, virtualenvs, caches, `.env` files and earlier outputs never upload.
- [`JOBS.md`](JOBS.md), served at `gpu4agents.jambu.ai/jobs.md`: the contract an agent follows to write a job.
- `gpu init --jobs` writes a `jambu.yaml` for a machine that serves no model (`runtime.engine: none`, PyTorch 2.8 with CUDA 12.8). `model` is now optional when nothing is served. `--min-vram-gb` sets the GPU size.
- MCP tools `gpu_job_run`, `gpu_job_status`, `gpu_job_pull` and `gpu_job_cancel`.
- The watchdog loads extensions the CLI uploads once the machine is up (`POST /extend`), so the boot script stays under Vast.ai's 16 KB limit. The job runner is the first one.

### Changed
- The boot payload is base85 instead of base64, about 700 bytes smaller.
- The default image for `runtime.engine: none` is `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` (was 2.4.0 with CUDA 12.1).

### Fixed
- A machine with `runtime.engine: none` stayed in "starting" until the boot grace ran out (about 45 minutes), so an unused one could not idle out sooner.

### Upgrading
- Machines rented by an earlier version have a watchdog that cannot load the job runner. `gpu job run` says so; `gpu setup --recreate` replaces the machine.

## [0.7.0] - 2026-11-02

### Added
- Any GPU provider. An adapter can live in the project (`provider.plugin: ./gpu_providers/acme.py:AcmeProvider` in `jambu.yaml`) or in an installed package that declares a `gpu4agents.providers` entry point. Neither needs a change to gpu4agents. Vast.ai stays built in.
- `gpu providers new NAME` writes an adapter skeleton with every method that needs the provider's API marked. `gpu init --provider NAME` writes a `jambu.yaml` that loads it.
- [`PROVIDERS.md`](PROVIDERS.md), served at `gpu4agents.jambu.ai/providers.md`: the steps an agent follows to add a provider, from the skeleton to one test rental with the user's approval.
- The provider contract has `credentials_url` and `verify_credentials()`, which `gpu login` uses for every provider.
- Plugin manifests in the style of [Humanizer](https://github.com/blader/humanizer): a Claude Code marketplace (`/plugin marketplace add jambuai/gpu4agents`), a Cursor plugin, and Codex metadata in `skills/gpu4agents/agents/openai.yaml`. Each release attaches `gpu4agents-skill.zip` for Claude.ai and Claude Desktop.

### Changed
- `gpu login` works with any provider: `--provider NAME` picks it (default: the project's, else `GPU_PROVIDER`, else Vast.ai), it prompts for each credential the adapter declares, and it saves `GPU_PROVIDER` so account-wide commands outside a project use that provider. `--json` output now includes `provider`.
- The skill, `INSTALL.md`, the MCP server's instructions and the installer no longer assume Vast.ai. When no account is connected, the agent asks which provider the user wants.
- Docs and the website were edited for plain language.

## [0.6.0] - 2026-11-02

### Added
- **Agents install it themselves.** Paste one line into Claude Code, Codex, Gemini CLI or Cursor; the agent follows [`INSTALL.md`](INSTALL.md) (served at `gpu4agents.jambu.ai/install.md`) and sets everything up, without renting anything.
- `install.sh`: needs only `curl`. Installs uv if missing and `gpu4agents` with a Python uv downloads when needed, removes an old `jambu-gpu` tool, and runs `gpu agent install` for the runtimes it finds (`--agent` to pick one).
- `gpu login`: the user types the Vast.ai key into a hidden prompt; it is checked against the API, then saved in `~/.gpu/credentials` (mode 600). `--check` reports whether a working key is found and where; `--stdin` reads it from a pipe.
- `gpu agent install -t codex` (skill in `.agents/skills/`, MCP server in `~/.codex/config.toml`), `-t gemini` (skill in `.agents/skills/`, MCP server in `.gemini/settings.json`) and `-t auto` (every runtime found).
- The skill is published at `skills/gpu4agents/SKILL.md`, so `npx skills add jambuai/gpu4agents` installs it, and it now covers installation, connecting the account, monitoring (`status`, `logs`, `events`, `ls`, `sweep`) and the exit codes.

### Changed
- The skill is named `gpu4agents` (it was `gpu`). `gpu agent install` replaces the old `gpu` skill folder it wrote before; a folder of the same name from someone else is left alone.
- Cursor now gets the skill in `.agents/skills/` instead of `.claude/skills/`.

## [0.5.0] - 2026-11-02

### Changed
- **Renamed to GPU for Agents.** The package is now `gpu4agents` on PyPI (it was `jambu-gpu`) and the module is `gpu4agents`. The `gpu` command, the MCP server and tool names, `jambu.yaml`, `.gpu/`, `~/.gpu` and the labels on running instances are unchanged, so existing projects and machines keep working.
- The repository moved to [jambuai/gpu4agents](https://github.com/jambuai/gpu4agents); the old URLs redirect.
- New website: [gpu4agents.jambu.ai](https://gpu4agents.jambu.ai).

### Added
- `gpu --version` (same as `gpu version`).

### Migrating
- `pipx uninstall jambu-gpu && pipx install gpu4agents` (or `uv tool install gpu4agents`).
- A `jambu_gpu` alias module ships with the package, so sweep timers that run `python -m jambu_gpu sweep --apply` keep working; `gpu sweep --install-timer` rewrites them for `gpu4agents`.
- `jambu-gpu` 0.5.0 on PyPI is a transition release that installs `gpu4agents`.

## [0.4.1] - 2026-10-25

### Fixed
- A stalled image pull no longer costs 30 minutes per host. `gpu setup` replaces a host whose pull shows no progress for `health.pull_stall_timeout` (default `10m`; `off` disables it). The host is destroyed, remembered as bad for 24h, and another is rented. A host that pulls slowly but steadily still waits for `boot_timeout`.

## [0.4.0] - 2026-10-25

### Added
- `gpu mcp`: a local MCP server (stdio) with 13 tools, from `gpu_init` to `gpu_destroy`. `gpu_setup` runs in the background and re-attaches on each call, so a long first rent never hits a tool timeout.
- A bundled skill that tells the agent to show the price and ask before renting, wait out a slow setup, never touch `VAST_API_KEY`, and clean up.
- `gpu agent install` (`-t claude | cursor | desktop`, `--global`) writes the skill and registers the server.

### Fixed
- `gpu status` and `gpu logs` work during a setup (`"busy": true`); a held project lock is exit code 12.
- The last host that failed when setup gave up is remembered as bad.
- On Vast the vLLM image defaults to `vastai/vllm:v0.32.0-cuda-13.0`, cached on Vast hosts.

## [0.3.1] - 2026-10-25

### Fixed
- Vast: floor the GPU compute capability (vLLM: 8.0 on CUDA-13 images, 7.0 on CUDA-12), overridable with `compute.gpu.compute_cap_min`, so old cards behind a new driver are no longer rented.

## [0.3.0] - 2026-10-24

### Changed
- Files live in `.gpu/` (per project) and `~/.gpu` (per user) instead of `.jambu`. The first command renames the old directories. `GPU_HOME` overrides `~/.gpu`.

## [0.2.0] - 2026-10-24

### Added
- The watchdog retries a failed stop, re-arms on every restart and runs under a supervisor; inference traffic counts as activity; stopped instances are destroyed after `lifecycle.stopped_ttl`.
- `gpu ls` and `gpu sweep` (with a systemd timer) guard every project and clean up orphans.
- A per-instance endpoint key; `gpu --json setup` / `gpu env` return `base_url`, `api_key` and `model`.
- [docs/INTEGRATION.md](docs/INTEGRATION.md) and a one-file TypeScript client.

[0.6.0]: https://github.com/jambuai/gpu4agents/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/jambuai/gpu4agents/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/jambuai/gpu4agents/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/jambuai/gpu4agents/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/jambuai/gpu4agents/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/jambuai/gpu4agents/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jambuai/gpu4agents/releases/tag/v0.2.0
