"""`gpu lock|unlock|stop|destroy|guard` - lifecycle control."""

from __future__ import annotations

import typer
from rich.text import Text

from ..core.durations import parse_duration
from ..core.errors import ConfigError, JambuError
from ..core.state import to_iso
from ._common import console, get_context, handle, print_json


policy_app = typer.Typer(
    help="Lifecycle/budget policy of the running machine.", no_args_is_help=True
)


@policy_app.command("sync")
def policy_sync_command(ctx: typer.Context) -> None:
    """Push gpu.yaml lifecycle/budget edits (cap, idle, lifetime) to the live watchdog.

    The watchdog enforces these on its own; editing gpu.yaml while a machine
    runs otherwise leaves it on the old values until the next recreate.
    """
    context = get_context(ctx)
    try:
        result = context.engine().policy_sync()
    except JambuError as exc:
        handle(exc)
        return
    if context.json:
        print_json(result)
    else:
        _print_policy_sync(result)
    # A machine that exists but did not get the edit is the exact failure this
    # command guards against: a non-zero exit so a script or agent notices.
    if result.get("instance_id") and result.get("reason") in ("unreachable", "no_watchdog_endpoint"):
        raise typer.Exit(1)


def _print_policy_sync(result: dict) -> None:
    reason = result.get("reason")
    instance = result.get("instance_id")
    if reason == "no_instance":
        console.print(Text("no running machine; nothing to sync", style="dim"))
        return
    if reason == "disabled":
        console.print(Text("the watchdog is disabled in gpu.yaml; nothing to sync", style="yellow"))
        return
    if reason in ("unreachable", "no_watchdog_endpoint"):
        console.print(
            Text(
                "could not reach the watchdog; the machine still enforces its old policy. "
                "If it is stopped, `gpu setup` applies the edit on restart; otherwise retry "
                "`gpu policy sync` once it answers.",
                style="yellow",
            )
        )
        return
    if reason == "in_sync":
        console.print(Text(f"policy already in sync on {instance}", style="green"))
        return
    for field, change in (result.get("changed") or {}).items():
        console.print(f"~ {field}: {change['old']} -> {change['new']}")
    decision = result.get("decision") or {}
    if decision.get("action") in ("stop", "destroy"):
        console.print(
            Text(
                f"! this makes the watchdog {decision['action']} the machine now "
                f"({decision.get('reason')})",
                style="bold yellow",
            )
        )
    console.print(Text(f"synced {len(result.get('changed') or {})} field(s) to {instance}", style="green"))


def keepalive_command(
    ctx: typer.Context,
    duration: str = typer.Option(
        "10m", "--for", help="How long to hold the machine, e.g. 30m or 2h."
    ),
    label: str = typer.Option(
        "keepalive", "--label", help="Label recorded with the lease (shown in `gpu status`)."
    ),
) -> None:
    """Hold the running machine open while background work makes no requests.

    Unlike `gpu lock`, a keepalive lease is subordinate to the hard caps: it
    stops the idle watchdog from shutting the machine down under work that is
    quiet at the endpoint (an orchestrated mission thinking, dispatching or
    waiting), but it never outruns max_lifetime or the session budget. It
    blocks for the duration, renewing a heartbeat, then releases.
    """
    context = get_context(ctx)
    try:
        seconds = parse_duration(duration)
        if not seconds or seconds <= 0:
            raise ConfigError("--for must be a positive duration, e.g. 30m")
        engine = context.engine()
        result = engine.keepalive(seconds, label=label)
    except ValueError as exc:
        handle(ConfigError(str(exc)))
        return
    except JambuError as exc:
        handle(exc)
        return
    if context.json:
        print_json(result)
        return
    from ..core.durations import format_duration

    console.print(
        Text(f"+ held the machine for {format_duration(result['held_seconds'])} "
             f"(label '{result['label']}'); released", style="yellow")
    )


def lock_command(
    ctx: typer.Context,
    duration: str = typer.Option(
        "", "--for", help="Lock TTL, e.g. 2h. Omit to use lifecycle.lock.default_ttl."
    ),
    reason: str = typer.Option("", "--reason", help="Why the instance must stay up."),
) -> None:
    """Prevent automatic shutdown until the lock expires (spec section 11)."""
    context = get_context(ctx)
    try:
        engine = context.engine()
        if duration:
            ttl = parse_duration(duration)
        else:
            ttl = engine.config.lock_default_ttl_s
        result = engine.lock(ttl, reason=reason)
    except ValueError as exc:
        handle(ConfigError(str(exc)))
        return
    except JambuError as exc:
        handle(exc)
        return

    if context.json:
        print_json(result)
        return
    until = result.get("locked_until")
    console.print(
        Text(
            f"+ locked until {to_iso(until)}" if until else "+ locked indefinitely",
            style="yellow",
        )
    )


def unlock_command(ctx: typer.Context) -> None:
    """Resume normal lifecycle rules."""
    context = get_context(ctx)
    try:
        result = context.engine().unlock()
    except JambuError as exc:
        handle(exc)
        return
    if context.json:
        print_json(result)
        return
    console.print(Text("+ unlocked; idle and lifetime rules resume", style="green"))


def stop_command(
    ctx: typer.Context,
    reason: str = typer.Option("manual", "--reason", help="Recorded with the stop event."),
) -> None:
    """Stop the compute resource (idempotent)."""
    context = get_context(ctx)
    try:
        result = context.engine().stop(reason=reason)
    except JambuError as exc:
        handle(exc)
        return
    if context.json:
        print_json(result)
        return
    if result.get("warning"):
        console.print(Text(f"! {result['warning']}", style="yellow"))


def destroy_command(
    ctx: typer.Context,
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
    reason: str = typer.Option("manual", "--reason", help="Recorded with the destroy event."),
    discard_outputs: bool = typer.Option(
        False,
        "--discard-outputs",
        help="Destroy even if job results could not be downloaded first (they are deleted).",
    ),
) -> None:
    """Destroy the remote resource (idempotent). Job results are downloaded first."""
    context = get_context(ctx)
    try:
        engine = context.engine()
        if not yes and not context.json:
            state = engine.store.load()
            if state.instance_id:
                confirm = typer.confirm(
                    f"destroy instance {state.instance_id} on {engine.provider.display_name}?"
                )
                if not confirm:
                    console.print("aborted")
                    raise typer.Exit(1)
        result = engine.destroy(reason=reason, discard_outputs=discard_outputs)
    except JambuError as exc:
        handle(exc)
        return
    # The gateway is one shared daemon serving every project, so a per-project
    # destroy never stops it: this project's route simply goes stale and the
    # daemon answers 503 for it until `gpu setup` rents a new machine.
    if context.json:
        print_json(result)


def guard_command(
    ctx: typer.Context,
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Evaluate the policy without enforcing it."
    ),
) -> None:
    """Evaluate the lifecycle rule now (external controller path, spec section 14).

    The remote watchdog already does this on the instance. Use this from cron
    or CI as a second, independent enforcement path.
    """
    context = get_context(ctx)
    try:
        result = context.engine().guard_tick(apply=not dry_run)
    except JambuError as exc:
        handle(exc)
        return
    if context.json:
        print_json(result)
        return
    action = result.get("action")
    reason = result.get("reason")
    style = "yellow" if action != "none" else "green"
    console.print(Text(f"{action}: {reason}", style=style))


def adopt_command(
    ctx: typer.Context,
    instance_id: str = typer.Argument(..., help="The orphan's id, as `gpu ls` shows it."),
) -> None:
    """Take over a machine gpu rented whose project is gone (`gpu ls` shows it as orphan).

    Run it in the project that should own it. Where the provider keeps the
    machine's boot script (Vast.ai), its watchdog and model key come back and
    `gpu setup` reuses it if this gpu.yaml matches; otherwise it can still be
    watched, stopped and destroyed from here.
    """
    context = get_context(ctx)
    try:
        result = context.engine().adopt(instance_id)
    except JambuError as exc:
        handle(exc)
        return
    if context.json:
        print_json(result)
        return
    console.print(
        Text(
            f"+ adopted {result['instance_id']} ({result['gpu']}, {result['state']})",
            style="green",
        )
    )
    console.print(f"next: {result['next']}")
