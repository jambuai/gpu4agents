# 0.22.0 — multi-account & gateway hardening

**Status:** draft for approval · **Date:** 2026-12-17 · **Version:** 0.22.0

## Intent and why

The jambu-swarm runs many `gpu` children on one host, each carrying a different
provider account's key (the swarm's global key, a client's key, another cost
center's key), passed per call. Two peer sessions, reading 0.21.0 at commit
`087f605`, found places where that model breaks: one leaks the provider key into
processes that don't need it, one can mark a still-billing machine as destroyed
when the wrong account's key queries it, and the 0.21.0 gateway can route one
project's requests to another project's machine when a pre-0.21 daemon is left
running. This release makes gpu4agents safe to run with several accounts on one
host, and closes the routing hole.

The architecture this builds to (confirmed by João, 2026-12-17): keys are
resolved per operation and passed in the environment; each `gpu` child starts
with a clean env carrying only the resolved `VAST_API_KEY` / `RUNPOD_API_KEY` /
`LAMBDA_API_KEY`; one shared `GPU_HOME`; several accounts coexist on one host. A
project `.env` is only for gpu4agents used on its own.

## Goals

1. A `gpu claude` run never routes to the wrong project's machine, even when an
   old single-project daemon is already listening on the gateway port.
2. The provider key never reaches a process that has no provider work to do
   (the `claude` child, the gateway daemon).
3. A lifecycle command run with the wrong account's key fails loudly with a
   distinct exit code, and never rewrites local state to DESTROYED for a machine
   it cannot actually see.
4. A host can force env-only credential resolution, so no project `.env` or
   `~/.gpu/credentials` is silently consulted.

## Non-goals / anti-goals

- The swarm's Settings UI and per-operation key resolution live in the swarm,
  not here. gpu4agents only reads the env it is handed.
- No new providers, no change to the provider list.
- Not storing any provider API key in `.gpu/state.json` or anywhere in the repo
  tree. The fingerprint is the account id, which is not a secret, never the key.
- RunPod and Lambda account-id lookups are written from their API docs and
  shipped marked live-unverified (no account connected on this host to test).

## Constraints (Global)

- Version floor and version-sync discipline: 0.22.0 must match across
  `pyproject.toml`, `gpu4agents/__init__.py`, both `plugin.json`, `tests/test_docs.py`,
  a `CHANGELOG.md` `## [0.22.0] - 2026-12-17` section, `v0.22.0` in
  `site/web/docs/index.html`, and `prints 0.22.0 or later` in both byte-equal
  `SKILL.md` copies.
- Secrets only via Infisical + `devrun`; never write a key to disk or print one.
- TDD: every change lands test-first; full suite green before publish.

## Verified findings that shape the design

- **C (Vast, live):** `GET /instances/<foreign-or-unknown-id>/` → `200 {"instances": null}`,
  not `404`. A wrong-account machine therefore reads as "gone" through the
  instance endpoint. Account mismatch cannot be inferred from the instance
  query; it needs a separate account identity. **→ makes B necessary.**
- **Vast account identity:** `GET /users/current/` → `200` with a stable numeric
  `id`. Usable as the fingerprint source.
- `credential_env` (`core/config.py:291`) is declared and read nowhere (grep
  confirms). Dead field.
- Provider keys are inherited by the `claude` child (`cli/claude.py:120-126`,
  full `os.environ`) and by the detached gateway (`_ensure_gateway` Popen
  inherits env). The gateway resolves its upstream from a pure state read
  (`engine.connection(state)`), so it needs no provider key.

## Approaches considered

- **Per-op account detection with no stored fingerprint** — rejected: C proves
  the instance query cannot tell "destroyed" from "another account's", so there
  is nothing local to compare against without recording identity at setup.
- **Store a hash of the key** — rejected: a key rotation would read as a new
  account and false-positive every lifecycle op. The account id is stable across
  key rotation and is not a secret.
- **Chosen: record the provider account id at setup; compare on every
  lifecycle op.** Degrades cleanly when a provider can't report an id (no
  fingerprint → no mismatch check, current behavior).

## The design, by component

### Task 1 — Gateway self-identifies; `gpu claude` refuses a non-multiplexer

- `server.py` `do_HEAD` and the handler add a response header
  `X-Gpu4agents-Gateway: multiplex` and `X-Gpu4agents-Version: <__version__>`.
  A single-route (0.20/0.21 per-project) server omits the `multiplex` value
  (sends `single`), so the two are distinguishable.
- `cli/claude.py` `_listening` returns not a bool but the gateway kind read from
  that header (`multiplex` / `single` / `None` when nothing answers).
- `_ensure_gateway`: if a listener answers but is not `multiplex`, and its pid is
  this user's own gateway pidfile, stop it and start the multiplexer; if it is
  not ours (foreign pid / no pidfile), refuse with exit 12-style message naming
  the port and `gpu gateway stop`. If `multiplex`, proceed unchanged.
- `cli/gateway.py` `status` reports the kind and, for a foreign/legacy listener,
  says so.

### Task 2 — Strip provider keys from child environments (E)

- A single source of the provider key env-var names (derive from the registered
  providers: `VAST_API_KEY`, `RUNPOD_API_KEY`, `LAMBDA_API_KEY`, plus any
  `NAME__profile` variants present).
- `cli/claude.py`: remove those names from the `env` passed to `os.execve` for
  the `claude` child, and from the env the `gpu gateway start` Popen inherits.
- The gateway start path (`cli/gateway.py`) also scrubs them from its own
  daemon env, so a directly-run `gpu gateway start` daemon holds no key.

### Task 3 — Strict credentials mode (A)

- `GPU_CREDENTIALS=env-only` (default unset = today's env→file chain).
- `CredentialResolver`: in env-only mode, `get()` reads only `os.environ`; file
  sources are never parsed. `describe_sources()` reflects it.
- `account_credentials` (`cli/account.py`): in env-only mode, do not add
  registered projects' `.env` as sources.
- A missing key then yields the existing exit 5 path unchanged.

### Task 4 — Provider account id (fingerprint source)

- Provider contract gains `account_id(self) -> Optional[str]` (read-only,
  cached per process).
  - Vast: `GET /users/current/` → `str(id)`.
  - RunPod / Lambda: from API docs, marked live-unverified in code comments.
  - A provider that can't report one returns `None`.

### Task 5 — Record + enforce the fingerprint (B), and the mismatch exit code

- New error/exit code `ACCOUNT_MISMATCH = 13`.
- At setup, after provisioning, write `provider_account_id` (and `provider`) into
  `.gpu/state.json`.
- `engine.py` status/stop/destroy: before the "not found → DESTROYED" transition
  (`engine.py:407-446`), if state has a recorded `provider_account_id` and the
  live `account_id()` is known and differs, raise `ACCOUNT_MISMATCH` instead of
  marking DESTROYED. If `account_id()` is `None` (provider can't say, or a
  transient error), do not claim mismatch — fall through to current behavior.
- `vast/provider.py` stop/destroy treat NotFound as success only after the
  account check has passed (the engine gates it; the provider stays dumb).

### Task 6 — Sweep honors the fingerprint (F)

- `gpu sweep` skips any machine whose recorded `provider_account_id` does not
  match the account id of the key it resolved, reporting it as "another
  account's" rather than acting on it.
- Docs (`docs/` + `SWEEP`/sweep help): warn hosts that pass keys per call that a
  file-key sweep timer only reconciles the account its file key resolves to.

### Task 7 — Remove dead `credential_env` (D); version bump + changelog + docs

- Delete `WatchdogConfig.credential_env`. Confirm the watchdog's existing
  self-destroy credential path is correct under multi-account (the credential
  delivered to the instance at setup is the renting account's); document it.
- Version-sync bump to 0.22.0 across all nine locations; CHANGELOG section;
  docs prose for env-only mode, the mismatch exit code, and the sweep warning.

## Review focus (inputs no task's happy path exercises)

- A gateway listener that is this user's own stale single-route daemon vs. a
  foreign process on the port — Task 1 must stop the first and refuse the second.
- `account_id()` raising / timing out mid-lifecycle — Task 5 must not turn a
  transient provider error into a false DESTROYED or a false mismatch.
- env-only mode with the key only in a project `.env` — Task 3 must return
  missing (exit 5), not silently read the file.
- A key rotation on the same account — Task 5 must not read as a mismatch
  (fingerprint is the account id, stable across rotation).
- A provider that returns `None` for `account_id()` — B must degrade to today's
  behavior, not block every lifecycle op.

## What's left to the builder

Exact signatures, test names, and step order come in the plan. Header spelling,
exit-code constant placement, and the env-var scrub helper location are the
builder's to site idiomatically, following existing patterns.
