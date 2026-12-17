# 0.22.0 multi-account & gateway hardening — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make gpu4agents safe to run with several provider accounts on one host, and stop `gpu claude` ever routing to the wrong project's machine.

**Architecture:** Keys are resolved per operation and passed in the env; each `gpu` child gets a clean env with only the resolved provider key; one shared `GPU_HOME`. The gateway self-identifies so `gpu claude` won't hand work to a pre-0.21 daemon. Lifecycle commands verify the account before trusting a "not found".

**Tech Stack:** Python 3.12, Typer CLI, httpx, stdlib http.server, pydantic-ish `_Base` config, pytest.

**Spec:** docs/superpowers/specs/2026-12-17-multi-account-gateway-hardening-design.md

## Global Constraints

- Version-sync: 0.22.0 must match across `pyproject.toml`, `gpu4agents/__init__.py` (`__version__`), `.claude-plugin/plugin.json`, `.cursor-plugin/plugin.json`, `tests/test_docs.py` (`VERSION`), a `CHANGELOG.md` `## [0.22.0] - 2026-12-17` section, `v0.22.0` in `site/web/docs/index.html`, and `prints 0.22.0 or later` in BOTH `gpu4agents/agent/skill/SKILL.md` and `skills/gpu4agents/SKILL.md` (byte-equal). `tests/test_docs.py` enforces this.
- Secrets only via Infisical + `devrun`; never write a key to disk, never print one. The account fingerprint is the account id (not a secret), never the key.
- TDD on every task. Run the full suite with `uv run pytest`; it is >120s, so run it backgrounded to a scratch file and read the tail. Capture the exit code separately (`pytest ... ; echo EXIT=$?`), never via `| tail`.
- `conftest`'s autouse `jambu_home` fixture isolates `GPU_HOME` per test.

## Review Focus

- A gateway listener that is this user's own stale single-route daemon vs. a foreign process on the port — Task 1 stops the first, refuses the second. Test both.
- `account_id()` raising or timing out mid-lifecycle — Task 5 must not turn a transient provider error into a false DESTROYED or a false mismatch. Test the raise path.
- env-only mode with the key only in a project `.env` — Task 3 returns missing (exit 5), does not read the file. Test it.
- A key rotation on the same account — Task 5 must not read as a mismatch (fingerprint is the stable account id). Test with same id, new key.
- A provider whose `account_id()` returns `None` — Task 5 degrades to today's DESTROYED behavior, does not block. Test it.

---

### Task 1: Gateway self-identifies; `gpu claude` refuses a non-multiplexer

**Files:**
- Modify: `gpu4agents/gateway/server.py` (handler headers; `GatewayServer` already knows `_adapter_name` = "multiplex" vs the adapter name)
- Modify: `gpu4agents/cli/claude.py` (`_listening`, `_ensure_gateway`)
- Modify: `gpu4agents/cli/gateway.py` (`status` reports the kind)
- Test: `tests/test_gateway.py`, `tests/test_claude_cli.py`

**Interfaces:**
- Produces: response header `X-Gpu4agents-Gateway: multiplex|single` on every response and on `HEAD /`; `claude._gateway_kind(host, port) -> str | None` returning `"multiplex"`, `"single"`, or `None`.
- Consumes: `gw_process.read_pidfile()`, `gw_process.stop_gateway()`, `gw_process.listen_host_port()` (Task uses existing user-level pidfile API).

- [ ] **Step 1: Write failing tests.** In `tests/test_gateway.py`: `test_gateway_head_identifies_as_multiplex` — start a `GatewayServer(..., resolver=...)`, HEAD `/`, assert header `X-Gpu4agents-Gateway == "multiplex"`. `test_single_route_server_identifies_as_single` — a `GatewayServer(adapter, source)`, assert the header is `"single"`. In `tests/test_claude_cli.py`: `test_ensure_gateway_refuses_foreign_single_daemon` — a stub listener answering HEAD with header `single` and no matching user pidfile; assert `_ensure_gateway` raises/exits without starting a child and the message names `gpu gateway stop`. `test_ensure_gateway_restarts_own_stale_single_daemon` — header `single` but `read_pidfile()` returns the listener's pid; assert `stop_gateway` is called then the multiplexer start is spawned.
- [ ] **Step 2: Run them, verify they fail** (`uv run pytest tests/test_gateway.py -k identifies tests/test_claude_cli.py -k ensure_gateway -v`). Expected: FAIL (header absent; `_ensure_gateway` returns bool).
- [ ] **Step 3: Implement.** In `server.py`, store `self._kind = "multiplex" if resolver else "single"` on the handler closure (pass it into `make_handler`); add `self.send_header("X-Gpu4agents-Gateway", kind)` in `_proxy`'s response, `_error`, and `do_HEAD`. In `claude.py`, replace `_listening` with `_gateway_kind(host, port) -> Optional[str]` (HEAD `/`, read the header; `None` on `OSError`/non-200). Rework `_ensure_gateway`: `kind = _gateway_kind(...)`; if `"multiplex"` return; if `"single"` and `gw_process.read_pidfile()` is the listener's owner → `stop_gateway()` then start; if `"single"` and not ours → `err_console.print` a refusal naming the port and `gpu gateway stop`, `raise typer.Exit(12)`; if `None` → start as today.
- [ ] **Step 4: Run tests, verify pass** (same command). Expected: PASS.
- [ ] **Step 5: Update `cli/gateway.py` status** to include `"kind"` from the header (reuse `_gateway_kind`) and have the human output say `legacy single-project daemon` when not multiplex. Extend an existing status test to assert the key is present.
- [ ] **Step 6: Commit** `feat(gateway): self-identify as multiplex; gpu claude refuses a legacy daemon`.

### Task 2: Strip provider keys from child environments (E)

**Files:**
- Create: `gpu4agents/core/provider_keys.py` (`PROVIDER_KEY_NAMES: tuple[str,...]`, `scrub_provider_keys(env: dict) -> dict`)
- Modify: `gpu4agents/cli/claude.py` (scrub the exec env and the `gpu gateway start` Popen env)
- Modify: `gpu4agents/cli/gateway.py` (scrub the daemon's own env on `start`)
- Test: `tests/test_claude_cli.py`, `tests/test_gateway.py`

**Interfaces:**
- Produces: `scrub_provider_keys(env)` returns a copy with every `VAST_API_KEY`, `RUNPOD_API_KEY`, `LAMBDA_API_KEY` and any `NAME__<profile>` variant removed. `PROVIDER_KEY_NAMES` derived from the three built-in providers.

- [ ] **Step 1: Write failing tests.** `test_scrub_removes_provider_keys_and_profile_variants` — input dict with `VAST_API_KEY`, `VAST_API_KEY__staging`, `RUNPOD_API_KEY`, `LAMBDA_API_KEY`, `PATH`, `HF_TOKEN`; assert all three families gone, `PATH`/`HF_TOKEN` kept. `test_claude_env_has_no_provider_key` — monkeypatch `os.environ` with `VAST_API_KEY`, call the env builder path used by `claude_command` (factor the env assembly so it is testable), assert absent.
- [ ] **Step 2: Run, verify fail.** Expected: module/function missing.
- [ ] **Step 3: Implement** `provider_keys.py`; in `claude.py` wrap the `env` dict passed to `os.execve` with `scrub_provider_keys`, and pass `env=scrub_provider_keys(os.environ.copy())` to the `_ensure_gateway` Popen. In `gateway.py` `start_command`, scrub `os.environ` before the server reads it (set via the detached process env).
- [ ] **Step 4: Run tests, verify pass.**
- [ ] **Step 5: Commit** `feat(security): strip provider keys from gpu claude and the gateway env`.

### Task 3: Strict credentials mode (A)

**Files:**
- Modify: `gpu4agents/core/credentials.py` (`CredentialResolver`)
- Modify: `gpu4agents/cli/account.py` (`account_credentials` honors env-only)
- Test: `tests/test_credentials.py` (or the file where `CredentialResolver` is tested)

**Interfaces:**
- Produces: `CredentialResolver(..., env_only: bool = <read GPU_CREDENTIALS=='env-only'>)`. In env-only mode `get()`/`file_source()`/`describe_sources()` ignore file sources.

- [ ] **Step 1: Write failing tests.** `test_env_only_ignores_project_dotenv` — write a `.env` with `VAST_API_KEY=x`, construct the resolver with `GPU_CREDENTIALS=env-only` (monkeypatch env), assert `get("VAST_API_KEY")` is `None` and the name shows in `missing([...])`. `test_env_only_still_reads_environment` — same mode, set the key in `os.environ`, assert `get` returns it. `test_default_mode_unchanged` — no env var, `.env` present, assert `get` returns the file value (regression guard).
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement.** Add `env_only` defaulting to `os.environ.get("GPU_CREDENTIALS") == "env-only"`; when true, `self.sources = []` (env lookup in `get()` stays). Make `account_credentials` pass no `extra_sources` and rely on the same flag.
- [ ] **Step 4: Run tests, verify pass.**
- [ ] **Step 5: Commit** `feat(credentials): GPU_CREDENTIALS=env-only skips file fallback`.

### Task 4: Provider account id (fingerprint source)

**Files:**
- Modify: `gpu4agents/providers/base.py` (`account_id` on `GPUProvider`, default `None`)
- Modify: `gpu4agents/providers/vast/provider.py` + `.../vast/client.py` (`current_user()` → id)
- Modify: `gpu4agents/providers/runpod/provider.py`, `.../lambda/provider.py` (from docs, marked unverified)
- Test: `tests/test_vast*.py` (the file where the Vast client/provider is tested)

**Interfaces:**
- Produces: `GPUProvider.account_id(self) -> Optional[str]` (cached per instance). Vast: `str(client.current_user()["id"])` via `GET /users/current/`. A provider that cannot answer returns `None`.

- [ ] **Step 1: Write failing test.** `test_vast_account_id_from_current_user` — a fake transport returning `{"id": 440774, ...}` for `GET /users/current/`; assert `provider.account_id() == "440774"` and a second call does not re-request (cached).
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement** `VastClient.current_user()` (`request("GET","/users/current/")`) and `VastProvider.account_id()` with a cached attribute; base default returns `None`; RunPod/Lambda read their account/me endpoint with a `# live-unverified` comment, returning `None` on any error.
- [ ] **Step 4: Run test, verify pass.**
- [ ] **Step 5: Commit** `feat(providers): account_id() for the account fingerprint`.

### Task 5: Record + enforce the fingerprint (B); exit 13

**Files:**
- Modify: `gpu4agents/core/errors.py` (`AccountMismatchError`, exit 13)
- Modify: `gpu4agents/core/state.py` (`RuntimeState.provider_account_id`, in `to_dict`/`from_dict`)
- Modify: `gpu4agents/core/engine.py` (record at setup; guard in `_reconcile` before the `not status.exists` DESTROYED transition; same guard before `stop`/`destroy`)
- Test: `tests/test_engine.py` / `tests/test_lifecycle*.py` (where reconcile/destroy are tested), `tests/test_state.py`

**Interfaces:**
- Consumes: `self.provider.account_id()` (Task 4).
- Produces: `AccountMismatchError(exit_code=13)`; `RuntimeState.provider_account_id: Optional[str]`; `Engine._assert_account(state)` raising `AccountMismatchError` when `state.provider_account_id` and a known-live id differ.

- [ ] **Step 1: Write failing tests.** `test_state_roundtrips_provider_account_id` — set it, `to_dict`/`from_dict`, assert preserved. `test_reconcile_raises_on_account_mismatch` — state has `provider_account_id="A"`, provider `status` returns `exists=False` and `account_id()=="B"`; assert `AccountMismatchError` (exit 13) and that state is NOT cleared to DESTROYED. `test_reconcile_destroys_when_account_matches` — ids equal, `exists=False`; assert DESTROYED as today. `test_reconcile_destroys_when_account_id_unknown` — `account_id()` returns `None`; assert DESTROYED (degrade). `test_reconcile_no_false_mismatch_on_key_rotation` — ids equal (same account, different key); assert no raise. `test_assert_account_ignores_transient_error` — `account_id()` raises `ProviderError`; assert no mismatch raised (treated as unknown).
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement.** Add the error and state field (+ serialization). In `engine.py`: on a successful setup, set `state.provider_account_id = self.provider.account_id()` before save. Add `_assert_account(state)`: `recorded = state.provider_account_id; live = self._safe_account_id()` (swallow `ProviderError`→None); `if recorded and live and recorded != live: raise AccountMismatchError(...)`. Call it at the top of the `if not status.exists:` branch in `_reconcile`, and at the entry of the stop and destroy paths.
- [ ] **Step 4: Run tests, verify pass.**
- [ ] **Step 5: Commit** `feat(lifecycle): account fingerprint guards status/stop/destroy (exit 13)`.

### Task 6: Sweep honors the fingerprint (F)

**Files:**
- Modify: `gpu4agents/core/sweep.py`
- Modify: docs (`docs/` sweep section) + sweep `--help`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Consumes: `RuntimeState.provider_account_id`, `provider.account_id()`.

- [ ] **Step 1: Write failing test.** `test_sweep_skips_other_accounts_machine` — a tracked project whose `state.provider_account_id="A"` while the resolved key's `account_id()=="B"`; assert sweep reports it as another account's and does not stop/destroy it. `test_sweep_acts_on_matching_account` — ids equal; assert it is eligible as before.
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement** the skip in the sweep reconcile loop; add the reason to its report; add a `docs` warning that a file-key sweep timer only reconciles the account its file key resolves to.
- [ ] **Step 4: Run tests, verify pass.**
- [ ] **Step 5: Commit** `feat(sweep): skip machines from another account; warn on per-call keys`.

### Task 7: Remove dead `credential_env` (D); release 0.22.0

**Files:**
- Modify: `gpu4agents/core/config.py` (delete `WatchdogConfig.credential_env`)
- Verify (read-only): the watchdog's on-instance self-destroy credential path is the renting account's; note it in the changelog/docs.
- Modify: all nine version-sync locations; `CHANGELOG.md`; docs prose.
- Test: `tests/test_docs.py` (version), plus any test asserting `credential_env`.

- [ ] **Step 1:** Grep for `credential_env` across the repo and tests; if any test references it, update it to the removal. Write/adjust the test that would fail on a stale version (`tests/test_docs.py` already does).
- [ ] **Step 2:** Confirm by reading the watchdog boot/credential code that removing `credential_env` changes no behavior (it is unread). Record the finding.
- [ ] **Step 3:** Delete the field. Bump version to 0.22.0 in all nine locations; add the `## [0.22.0] - 2026-12-17` CHANGELOG section (Added: env-only mode, account fingerprint + exit 13, gateway self-identify; Changed: gpu claude refuses a legacy daemon, sweep skips other accounts; Removed: dead credential_env). Add docs prose for env-only, exit 13, and the sweep warning.
- [ ] **Step 4:** Run the FULL suite (`uv run pytest`), backgrounded, capture `EXIT=$?`. Expected: all green.
- [ ] **Step 5: Commit** `feat: release 0.22.0 — multi-account & gateway hardening; remove dead credential_env`.

## Final step (outside the plan)

Build the wheel and publish 0.22.0 to PyPI only after the full suite is green AND João gives the publish go (it is outward-facing). Then refresh the global install and notify the two peer sessions with the pinned version.
