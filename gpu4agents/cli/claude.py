"""`gpu claude`: launch Claude Code wired to this project's model.

Turnkey: `gpu setup` serves the model behind the gateway; `gpu claude` reads
the same gpu.yaml, makes sure the gateway is up, and execs `claude` with the
Anthropic env it needs (base URL -> gateway, model + aliases, context window).
The gpu.yaml is the single source of truth; there is no separate settings file.

The gateway (adapter ``anthropic-openai``) is what lets Claude Code's Anthropic
wire talk to an OpenAI backend such as the ``llama`` engine; against a backend
that already speaks ``/v1/messages`` natively (vLLM) the ``anthropic`` adapter
works too.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

import typer

from ..core.config import RuntimeConfig
from ..core.errors import JambuError
from ..core.provider_keys import scrub_provider_keys
from ..gateway import process as gw_process
from ..gateway import service as svc
from ._common import err_console, get_context


ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com"
_LOCAL_AUTH_TOKEN = "gpu4agents-local"

# Every env var `claude_env` sets to point Claude Code at this project's LOCAL
# model, plus the placeholder auth token `claude_command` adds. `gpu spawn-claude`
# removes these only when it detects a `gpu claude` session (so it never molests
# a user's own Anthropic env). A test asserts claude_env's keys stay a subset of
# this, so a new alias can't silently leak onto the local endpoint.
LOCAL_MODEL_ENV_KEYS = (
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
    "DISABLE_NON_ESSENTIAL_MODEL_CALLS",
    "ANTHROPIC_AUTH_TOKEN",
)

# A delegated Anthropic child must go to Anthropic, not to Bedrock/Vertex: these
# redirect it to another backend, so they are always removed.
PROVIDER_REDIRECT_ENV_KEYS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)

# Secrets gpu/jambu put in the environment for its own work. A delegated Anthropic
# child needs none of them, and several are real credentials (the signed-proxy
# keys, the HF token, the GPU endpoint's own key under `gpu run`). These are
# always removed, on top of the provider API keys scrub_provider_keys handles.
CHILD_SECRET_ENV_KEYS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "GPU_DASHBOARD_TOKEN",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
)
# Everything the gpu/jambu stack passes under this prefix (JAMBU_API_KEY,
# JAMBU_RUNPOD_KEY, JAMBU_LAMBDA_KEY, JAMBU_LAMBDA_NONCE, ...) is internal to it.
CHILD_SECRET_ENV_PREFIXES = ("JAMBU_",)


def _is_gpu_claude_session(env: dict[str, str]) -> bool:
    """True if this environment was set up by `gpu claude` for the local model:
    the placeholder token, or a base URL on the gpu gateway's host:port."""
    if env.get("ANTHROPIC_AUTH_TOKEN") == _LOCAL_AUTH_TOKEN:
        return True
    base = env.get("ANTHROPIC_BASE_URL") or ""
    try:
        host, port = gw_process.listen_host_port()
    except Exception:
        return False
    return f":{port}/" in base and (host in base or "127.0.0.1" in base or "localhost" in base)


def anthropic_child_env(parent_env: dict[str, str] | None = None) -> dict[str, str]:
    """A copy of the environment safe to hand a delegated *Anthropic* ``claude``.

    It removes gpu/jambu secrets and provider keys unconditionally, and strips
    this project's local-model wiring only when it detects a ``gpu claude``
    session, so a user's own Anthropic env (a corporate gateway, their own token)
    is left alone. The machine's real ``ANTHROPIC_API_KEY`` is kept.

    This governs only what is passed in the environment; it does not sandbox the
    child, which can still read credentials from disk or a settings file. The
    caller pins ``ANTHROPIC_BASE_URL`` via ``--settings`` for that.
    """
    env = dict(os.environ if parent_env is None else parent_env)
    env = scrub_provider_keys(env)
    if env.get("ANTHROPIC_AUTH_TOKEN") == _LOCAL_AUTH_TOKEN:
        env.pop("ANTHROPIC_AUTH_TOKEN", None)
    if _is_gpu_claude_session(dict(os.environ if parent_env is None else parent_env)):
        for key in LOCAL_MODEL_ENV_KEYS:
            env.pop(key, None)
    for key in PROVIDER_REDIRECT_ENV_KEYS:
        env.pop(key, None)
    for key in list(env):
        if key in CHILD_SECRET_ENV_KEYS or key.startswith(CHILD_SECRET_ENV_PREFIXES):
            env.pop(key, None)
    return env


def claude_env(config: RuntimeConfig) -> dict[str, str]:
    """The Anthropic env Claude Code needs to use this project's model. The gateway
    is one per-user daemon; this project is the ``/<slug>`` route on it, and the
    model id and context length come from gpu.yaml."""
    host, port = gw_process.listen_host_port()
    slug = svc.project_slug(config.project_dir)
    base_url = f"http://{host}:{port}/{slug}"
    model = config.model.served_name or config.model.id
    ctx = config.runtime.context_length or 131072
    max_out = max(4096, min(32000, ctx // 8))
    return {
        "ANTHROPIC_BASE_URL": base_url,
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
        "CLAUDE_CODE_SUBAGENT_MODEL": model,
        # Claude Code assumes a 1M window for an unknown model id; pin it to what
        # the server actually serves so it manages context correctly.
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(ctx),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_out),
        # Skip Claude Code's non-essential model calls (title generation, etc.)
        # that a small local model serves slowly.
        "DISABLE_NON_ESSENTIAL_MODEL_CALLS": "1",
    }


def _gateway_kind(host: str, port: int):
    """``"multiplex"``, ``"single"``, or ``None`` — see ``gw_process.gateway_kind``."""
    return gw_process.gateway_kind(host, port)


def _ensure_gateway(context, host: str, port: int) -> None:
    """Make sure a >=0.22 multiplexer is listening, then return.

    A pre-0.22 single-project daemon answers the same port but routes every
    path to one project's machine, so handing `gpu claude` to it would serve
    this project from another project's GPU. If the stale daemon is ours (our
    pidfile points at a live process) we replace it; if it is a foreign process
    we refuse rather than route blind.
    """
    kind = _gateway_kind(host, port)
    if kind == "multiplex":
        return
    if os.environ.get("GPU_GATEWAY_SPAWN", "auto").strip().lower() == "never":
        # Fail closed instead of spawning a detached ad-hoc gateway. On a
        # systemd-managed host a momentarily-down unit would otherwise be
        # replaced by a process that fights the unit when Restart=always
        # revives it; the operator wants to start the unit, not race it.
        err_console.print(
            f"! no multiplexer gateway listening on {host}:{port} and "
            "GPU_GATEWAY_SPAWN=never; start it with "
            "`systemctl --user start jambu-gpu-gateway.service` "
            "(or `gpu gateway start`) and retry"
        )
        raise typer.Exit(12)
    if kind == "single":
        pid = gw_process.running_pid()
        # Only replace a legacy daemon we can confirm is ours: a live pid from
        # our pidfile whose process really is a gpu gateway. A stale pidfile the
        # OS reused for an unrelated process must never get that process killed.
        if pid is not None and gw_process.pid_is_gateway(pid):
            err_console.print(
                f"[dim]replacing a legacy single-project gateway on {host}:{port} ...[/dim]"
            )
            gw_process.stop_gateway()
        else:
            err_console.print(
                f"! {host}:{port} is serving a legacy single-project gateway that is not "
                "managed here; stop it with `gpu gateway stop` and retry"
            )
            raise typer.Exit(12)
    gpu_bin = shutil.which("gpu") or sys.argv[0]
    project_dir = str(context.config().project_dir)
    # stderr, never stdout: `gpu claude -p --output-format stream-json` pipes
    # stdout straight to Claude Code, and any line here would corrupt the stream.
    err_console.print(f"[dim]starting gateway on {host}:{port} ...[/dim]")
    subprocess.Popen(
        [gpu_bin, "gateway", "start"],
        cwd=project_dir,
        env=scrub_provider_keys(dict(os.environ)),  # the daemon needs no provider key
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # survives this process exec'ing into claude
    )
    for _ in range(20):
        if _gateway_kind(host, port) == "multiplex":
            return
        time.sleep(0.5)
    err_console.print(f"! gateway did not come up on {host}:{port}; run `gpu gateway start` manually")


def claude_command(
    ctx: typer.Context,
    args: List[str] = typer.Argument(None, help="Arguments passed through to `claude`."),
) -> None:
    """Ensure the gateway is up, then launch Claude Code wired to this model."""
    context = get_context(ctx)
    try:
        config = context.config()
    except JambuError as exc:
        err_console.print(f"error: {exc}")
        raise typer.Exit(2) from exc

    if config.gateway.adapter not in ("anthropic-openai", "anthropic"):
        # stderr, so the warning never lands on a piped stdout (stream-json).
        err_console.print(
            f"! gateway.adapter is '{config.gateway.adapter}'; Claude Code needs "
            "'anthropic-openai' (OpenAI backend) or 'anthropic' (native)"
        )
    host, port = gw_process.listen_host_port()
    _ensure_gateway(context, host, port)

    claude_bin = shutil.which("claude")
    if not claude_bin:
        err_console.print("error: `claude` (Claude Code) is not on PATH")
        raise typer.Exit(127)

    # The claude child does no provider work: strip the provider key so it never
    # carries (on a multi-account host) another account's credential.
    env = scrub_provider_keys({**os.environ, **claude_env(config)})
    # The model is yours, not Anthropic's: no Claude account is needed. The gateway
    # drops whatever credential Claude Code sends, so a placeholder skips its login.
    if not env.get("ANTHROPIC_API_KEY"):
        env.setdefault("ANTHROPIC_AUTH_TOKEN", "gpu4agents-local")
    argv = [claude_bin, *(args or [])]
    os.execve(claude_bin, argv, env)  # replace this process with Claude Code


def _has_anthropic_credential(env: dict[str, str]) -> bool:
    """A best-effort check that the machine has some Anthropic credential for the
    child: an API key or OAuth token in the env, or a stored OAuth login. It can
    miss a credential (a keychain login, an ``apiKeyHelper``), so it only softens
    a warning - it never blocks the run."""
    if env.get("ANTHROPIC_API_KEY") or env.get("CLAUDE_CODE_OAUTH_TOKEN"):
        return True
    config_dir = env.get("CLAUDE_CONFIG_DIR")
    roots = [Path(config_dir)] if config_dir else [Path.home() / ".claude", Path.home()]
    return any((root / ".credentials.json").exists() for root in roots)


def spawn_claude_command(
    ctx: typer.Context,
    prompt: str = typer.Argument(
        ..., help="The task to hand to a headless Anthropic Claude."
    ),
    cwd: Optional[Path] = typer.Option(
        None, "--cwd", exists=True, file_okay=False, dir_okay=True,
        help="Directory the child runs in.",
    ),
    max_turns: int = typer.Option(
        30, "--max-turns", min=1, help="Hard cap on the child's agent turns."
    ),
    permission_mode: str = typer.Option(
        "default",
        "--permission-mode",
        help="Claude Code permission mode for the child, passed explicitly. "
        "'default' denies edits in headless mode; 'acceptEdits' lets it edit; "
        "'bypassPermissions' removes the guardrails.",
    ),
    base_url: Optional[str] = typer.Option(
        None, "--base-url",
        help="Anthropic endpoint to pin the child to (default: api.anthropic.com, "
        "or the orchestrator's endpoint for a dispatched executor).",
    ),
    role: Optional[str] = typer.Option(
        None, "--role",
        help="Give the child a bundled role system prompt (e.g. 'orchestrator'); "
        "see `gpu agent role`.",
    ),
    timeout: Optional[int] = typer.Option(
        None, "--timeout", min=1,
        help="Seconds to wait for the child before killing it (default: no limit).",
    ),
    add_dir: Optional[List[Path]] = typer.Option(
        None, "--add-dir", exists=True,
        help="Extra directory the child may access (repeatable).",
    ),
) -> None:
    """Delegate a task to a headless Anthropic Claude (`claude -p`).

    Uses the machine's OWN Anthropic login (OAuth, or ANTHROPIC_API_KEY) - NOT
    this project's local model. It strips the local-model env a `gpu claude`
    session sets AND pins ANTHROPIC_BASE_URL via --settings, so even a project
    .claude/settings.json cannot steer the child onto the local gateway. gpu and
    provider secrets are removed from the child's environment.

    Each run spends your Anthropic account's quota or credit - the model is
    Anthropic's, not the local one.
    """
    claude_bin = shutil.which("claude")
    if not claude_bin:
        err_console.print("error: `claude` (Claude Code) is not on PATH")
        raise typer.Exit(127)

    from ..agent import orchestration as orch

    is_orchestrator = role == "orchestrator"
    # Depth invariant: only the top level starts an orchestrator, and an executor
    # may not spawn - so a mission is at most two spawn levels deep.
    try:
        orch.check_spawn_allowed(is_orchestrator=is_orchestrator)
    except JambuError as exc:
        err_console.print(f"error: {exc}")
        raise typer.Exit(2) from exc

    role_prompt_text = None
    if role is not None:  # an empty --role is an error, not a silent paid run
        from ..agent.role_prompts import role_prompt
        try:
            role_prompt_text = role_prompt(role)
        except JambuError as exc:
            err_console.print(f"error: {exc}")
            raise typer.Exit(2) from exc

    env = anthropic_child_env()

    # Resolve the endpoint: an explicit --base-url wins; a dispatched executor
    # inherits the orchestrator's endpoint; otherwise real Anthropic.
    resolved_base_url = base_url or os.environ.get(orch.BASE_URL_ENV) or ANTHROPIC_DEFAULT_BASE_URL

    depth = orch.current_depth()
    mission_id = os.environ.get(orch.MISSION_ENV)
    # The orchestrator owns a mission; an executor dispatched inside one draws on it.
    counter = None
    if is_orchestrator and not mission_id:
        mission_id = orch.new_mission_id()
    elif mission_id and not is_orchestrator and depth >= 1:
        counter = orch.MissionCounter(mission_id)
        try:
            counter.reserve()
        except JambuError as exc:
            err_console.print(f"error: {exc}")
            raise typer.Exit(2) from exc

    # Markers the child inherits (not JAMBU_-prefixed, so not scrubbed).
    env[orch.DEPTH_ENV] = str(depth + 1)
    if mission_id:
        env[orch.MISSION_ENV] = mission_id
    env[orch.BASE_URL_ENV] = resolved_base_url

    budget = orch.DEFAULT_BUDGET_USD if is_orchestrator else orch.EXECUTOR_BUDGET_USD

    # Always visible: this is not free and not the local model.
    err_console.print(
        f"spawn-claude: running on your Anthropic account ({resolved_base_url}); "
        f"this spends its quota or credit (capped at ${budget:g})."
    )
    if not _has_anthropic_credential(env):
        err_console.print(
            "! no Anthropic credential found in the environment: run `claude` once "
            "to log in, or set ANTHROPIC_API_KEY. (This never uses the local model.)"
        )
    if permission_mode == "default":
        err_console.print(
            "! --permission-mode default denies edits and most commands in headless "
            "mode; pass --permission-mode acceptEdits for the child to change files."
        )

    # Pin the endpoint and keep a checked-out repo from steering the child:
    #  - --setting-sources user drops the project's .claude/settings.json and
    #    settings.local.json, whose `env` block outranks --settings (only user
    #    settings remain, which --settings in turn overrides);
    #  - --settings pins ANTHROPIC_BASE_URL over any user-level env block;
    #  - --strict-mcp-config stops a repo's .mcp.json loading MCP servers into
    #    the delegated child.
    settings = json.dumps({"env": {"ANTHROPIC_BASE_URL": resolved_base_url}})
    argv = [
        claude_bin,
        "-p",
        "--permission-mode", permission_mode,
        "--max-turns", str(max_turns),
        "--max-budget-usd", f"{budget:g}",
        "--setting-sources", "user",
        "--settings", settings,
        "--strict-mcp-config",
    ]
    if is_orchestrator:
        # Let the orchestrator dispatch executors (the executor's own depth cap
        # and the mission counter bound how many and how deep).
        argv += ["--allowedTools", "Bash(gpu spawn-claude:*)", "Bash(gpu4agents spawn-claude:*)"]
        # Its dispatch Bash calls are long; don't let the Bash tool's ~2-minute
        # default kill a running executor.
        env.setdefault("BASH_DEFAULT_TIMEOUT_MS", "3600000")
        env.setdefault("BASH_MAX_TIMEOUT_MS", "7200000")
        # Resolve the gpu binary so the orchestrator dispatches with a real path,
        # not a bare `gpu` that a shell may alias, and tell it the live caps.
        gpu_bin = os.path.realpath(sys.argv[0]) if sys.argv and sys.argv[0] else "gpu4agents"
        role_prompt_text = (role_prompt_text or "") + (
            f"\n\n## Your environment\n\n"
            f"Dispatch executors with this exact command, not a bare `gpu`: `{gpu_bin} spawn-claude`.\n"
            f"Limits in force: at most {orch.MAX_CONCURRENT} executors at once, "
            f"{orch.MAX_TOTAL} over the mission, ${orch.DEFAULT_BUDGET_USD:g} total "
            f"(each executor capped at ${orch.EXECUTOR_BUDGET_USD:g}).\n"
        )
    if role_prompt_text is not None:
        argv += ["--append-system-prompt", role_prompt_text]
    for directory in add_dir or []:
        argv += ["--add-dir", str(directory)]
    # The prompt goes after `--` so a dash-leading task is never read as a flag.
    argv += ["--", prompt]

    # Hold the project's GPU for the whole mission. An orchestrated run goes
    # quiet at the model endpoint for minutes at a time (the agents are
    # thinking, dispatching executors, waiting on each other) while real work
    # is in flight; without a lease the idle watchdog reads that quiet as
    # "nobody is using this" and destroys the machine underneath the mission.
    # The lease is a heartbeated workload, so hard caps (max_lifetime, budget)
    # still win over it. Best-effort: if there is no project or no machine up,
    # the mission runs without a lease rather than failing to start.
    lease_cm: contextlib.AbstractContextManager = contextlib.nullcontext()
    mission_engine = None
    if is_orchestrator:
        try:
            mission_engine = get_context(ctx).engine()
            lease_cm = mission_engine.lease(label=f"orchestrator:{mission_id or 'mission'}")
            err_console.print(
                "keepalive: holding the GPU for this mission; it is released when the "
                "mission ends, and the machine's hard caps still apply."
            )
        except Exception as exc:  # noqa: BLE001 - a lease must never block the mission
            err_console.print(
                f"! keepalive lease unavailable ({exc}); the mission runs without one."
            )
            lease_cm = contextlib.nullcontext()
            mission_engine = None

    try:
        with lease_cm:
            result = subprocess.run(argv, env=env, cwd=str(cwd) if cwd else None, timeout=timeout)
    except subprocess.TimeoutExpired:
        err_console.print(f"error: executor exceeded --timeout {timeout}s and was killed")
        raise typer.Exit(124)
    finally:
        if counter is not None:
            counter.release()

    # If the mission failed and the machine is gone underneath it, name the
    # likely cause. A lease never outruns the hard caps, so max_lifetime or the
    # budget can destroy the GPU mid-mission; the child only ever saw a dead
    # endpoint, so without this it looks like an unexplained failure.
    if result.returncode and mission_engine is not None:
        try:
            info = mission_engine.status()
            if info.get("state") in (None, "none", "stopped", "destroyed"):
                reason = (info.get("decision") or {}).get("reason")
                err_console.print(
                    f"! the machine is {info.get('state') or 'gone'} and the mission failed: a "
                    "hard cap likely ended it (max_lifetime or the session budget)"
                    + (f"; watchdog reason: {reason}." if reason else ".")
                )
        except Exception:  # noqa: BLE001 - diagnosis must never mask the real exit code
            pass

    raise typer.Exit(result.returncode)
