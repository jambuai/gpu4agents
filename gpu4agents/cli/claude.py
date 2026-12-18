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

import os
import shutil
import subprocess
import sys
import time
from typing import List

import typer

from ..core.config import RuntimeConfig
from ..core.errors import JambuError
from ..core.provider_keys import scrub_provider_keys
from ..gateway import process as gw_process
from ..gateway import service as svc
from ._common import err_console, get_context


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
