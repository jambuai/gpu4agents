"""`gpu status` / `logs` / `events` - reconciled observability."""

from __future__ import annotations

import time

import typer
from rich.table import Table
from rich.text import Text

from ..core.durations import format_duration
from ..core.errors import JambuError
from ._common import (
    console,
    fmt_money,
    fmt_time,
    get_context,
    handle,
    kv_table,
    print_json,
    state_text,
)


def status_command(
    ctx: typer.Context,
    watch: float = typer.Option(
        0, "--watch", "-w", help="Refresh every N seconds (0 = once)."
    ),
) -> None:
    """Reconcile local and provider state, then report the normalized result."""
    context = get_context(ctx)
    while True:
        try:
            payload = context.engine().status()
        except JambuError as exc:
            handle(exc)
            return

        if context.json:
            print_json(payload)
            return

        _render(payload)
        if not watch:
            return
        time.sleep(max(2.0, watch))
        console.rule(style="dim")


def _render(payload: dict) -> None:
    decision = payload.get("decision") or {}
    watchdog = payload.get("watchdog") or {}
    rows = [
        ("state", state_text(payload.get("state", "unknown"))),
        ("provider", payload.get("provider")),
        ("instance", payload.get("instance_id") or "-"),
        ("model", payload.get("model")),
        ("endpoint", payload.get("endpoint") or "-"),
        ("created", fmt_time(payload.get("created_at"))),
        (
            "age",
            format_duration(payload.get("age_seconds"))
            if payload.get("age_seconds") is not None
            else None,
        ),
        ("idle", format_duration(payload.get("idle_seconds"))),
        ("cost", _cost(payload)),
        ("locked", _lock(payload)),
        (
            "watchdog",
            _watchdog(watchdog),
        ),
        ("guard", _guard(decision, payload)),
    ]
    console.print(kv_table("Runtime", rows))
    drift = payload.get("policy_drift") or []
    if drift:
        fields = "; ".join(
            f"{field}: local {local}, machine {machine}" for field, local, machine in drift
        )
        console.print(
            Text(
                f"POLICY DRIFT: gpu.yaml and the watchdog disagree ({fields}). "
                "The machine enforces its own values; run `gpu policy sync` (or "
                "`gpu setup`) to apply the local policy.",
                style="bold yellow",
            )
        )
    _render_endpoints(payload)
    if payload.get("instance_id") and not payload.get("busy") and payload.get("reconciled") is False:
        seen = fmt_time(payload.get("last_seen")) or "unknown"
        console.print(
            Text(
                f"STALE: {payload.get('stale_reason')}. This is the last saved state "
                f"(provider last saw the machine {seen}); it may have kept billing or be "
                "gone. Fix the provider access (gpu login --check) and run gpu status again.",
                style="bold red",
            )
        )

    workloads = [w for w in payload.get("workloads", []) if w["state"] in ("running", "queued")]
    recent = sorted(
        payload.get("workloads", []), key=lambda w: w.get("started_at") or 0, reverse=True
    )[:5]
    if recent:
        table = Table(title="Workloads", title_justify="left", box=None)
        for column in ("ID", "STATE", "LABEL", "STARTED", "RC"):
            table.add_column(column)
        for record in recent:
            table.add_row(
                record["id"],
                Text(
                    record["state"],
                    style="cyan" if record["state"] == "running" else "dim",
                ),
                (record.get("label") or "")[:48],
                fmt_time(record.get("started_at")) or "-",
                "-" if record.get("returncode") is None else str(record["returncode"]),
            )
        console.print(table)
    if workloads:
        console.print(
            Text(f"  {len(workloads)} active workload(s) hold the instance open", style="cyan")
        )
    serving = payload.get("serving")
    if serving:
        parts = [f"{serving['requests_running']} running", f"{serving['requests_waiting']} waiting"]
        if serving.get("kv_cache_pct") is not None:
            parts.append(f"KV cache {serving['kv_cache_pct']:g}%")
        console.print(Text("  serving: " + ", ".join(parts), style="dim"))


def _render_endpoints(payload: dict) -> None:
    """List every model endpoint when the instance serves more than one."""
    endpoints = payload.get("endpoints") or []
    if len(endpoints) <= 1:
        return
    rows = []
    for ep in endpoints:
        tag = "  (primary)" if ep.get("is_primary") else ""
        url = ep.get("base_url") or "-"
        routes = ", ".join(ep.get("routes") or [])
        detail = f"{url}   {routes}".rstrip()
        rows.append((f"{ep.get('name')}{tag}", detail))
    console.print(kv_table("Endpoints", rows))


def _cost(payload: dict) -> str:
    hourly = payload.get("hourly_cost_usd")
    session = payload.get("session_cost_usd")
    if hourly is None and session is None:
        return "-"
    parts = []
    if hourly is not None:
        parts.append(f"{fmt_money(hourly)}/h")
    if session:
        parts.append(f"{fmt_money(session)} this session")
    return "  ".join(parts) or "-"


def _lock(payload: dict) -> Text:
    if not payload.get("locked"):
        return Text("no", style="dim")
    until = fmt_time(payload.get("locked_until"))
    return Text(f"yes (until {until})" if until else "yes (indefinite)", style="yellow")


def _watchdog(watchdog: dict) -> Text:
    if not watchdog.get("enabled"):
        return Text("disabled - shutdown depends on this CLI staying alive", style="yellow")
    if watchdog.get("reachable"):
        return Text(f"live at {watchdog.get('url')}", style="green")
    if watchdog.get("installed"):
        return Text(
            f"unreachable ({watchdog.get('last_error') or 'no answer'})", style="yellow"
        )
    return Text("not installed", style="yellow")


def _guard(decision: dict, payload: dict) -> Text:
    action = decision.get("action", "none")
    reason = decision.get("reason") or "-"
    if action == "none":
        policy = payload.get("policy") or {}
        idle_timeout = policy.get("idle_timeout_s")
        idle = payload.get("idle_seconds") or 0
        if idle_timeout and reason == "within_policy":
            remaining = max(0.0, float(idle_timeout) - float(idle))
            return Text(
                f"ok ({reason}); auto-stop in {format_duration(remaining)} if idle",
                style="green",
            )
        if (decision.get("detail") or {}).get("idle_skipped"):
            return Text(f"ok ({reason}); idle left to the unreachable watchdog", style="yellow")
        return Text(f"ok ({reason})", style="green")
    return Text(f"{action} pending: {reason}", style="bold yellow")


def logs_command(
    ctx: typer.Context,
    lines: int = typer.Option(200, "--lines", "-n", help="How many lines to show."),
    source: str = typer.Option(
        "",
        "--source",
        "-s",
        help="runtime | onstart | watchdog (read on the instance through the "
        "watchdog), a service endpoint name (its own server log), or provider "
        "(container log). Default: runtime when the watchdog answers, else provider.",
    ),
) -> None:
    """Show the instance's logs: the model server's by default."""
    context = get_context(ctx)
    try:
        used, output = context.engine().read_logs(limit=lines, source=source or None)
    except JambuError as exc:
        handle(exc)
        return
    if context.json:
        print_json({"source": used, "lines": output})
        return
    for line in output:
        console.print(line, markup=False, highlight=False)


def events_command(
    ctx: typer.Context,
    limit: int = typer.Option(40, "--limit", "-n", help="How many events to show."),
    event: str = typer.Option("", "--event", help="Filter by event name."),
) -> None:
    """Show the structured lifecycle event log (spec section 24)."""
    context = get_context(ctx)
    try:
        engine = context.engine()
    except JambuError as exc:
        handle(exc)
        return
    records = engine.events.tail(limit=limit, event=event or None)
    if context.json:
        print_json({"events": records})
        return
    if not records:
        console.print(Text("no events recorded yet", style="dim"))
        return
    table = Table(title="Lifecycle events", title_justify="left", box=None)
    for column in ("TS", "EVENT", "DETAIL"):
        table.add_column(column)
    for record in records:
        detail = {
            k: v
            for k, v in record.items()
            if k not in ("ts", "event", "pid", "provider", "source")
        }
        table.add_row(
            str(record.get("ts", "")),
            Text(str(record.get("event", "")), style=_event_style(record.get("event", ""))),
            ", ".join(f"{k}={v}" for k, v in detail.items())[:110],
        )
    console.print(table)


def _event_style(event: str) -> str:
    if "error" in event or "failed" in event:
        return "red"
    if "guard" in event or "stopped" in event or "destroyed" in event:
        return "yellow"
    if "ready" in event or "created" in event:
        return "green"
    return "white"


# -- gpu eta / gpu wait: non-blocking boot progress --------------------------


def _render_eta(payload: dict) -> None:
    phase = payload.get("phase", "unknown")
    nxt = payload.get("next")
    if payload.get("ready"):
        console.print(Text(f"ready: {phase}", style="green"))
    elif payload.get("failed"):
        console.print(Text(f"failed: {payload.get('reason')}", style="bold red"))
    elif payload.get("eta_s") is None:
        # Off the ladder but not ready or failed (stopped, none): no countdown.
        console.print(Text(phase, style="yellow"))
    else:
        pct = int(round((payload.get("progress") or 0.0) * 100))
        left = "over estimate" if payload.get("overdue") else f"~{format_duration(payload['eta_s'])} left"
        elapsed, total = payload.get("elapsed_s"), payload.get("estimated_total_s")
        tail = (
            f" [dim]elapsed {format_duration(elapsed)} of ~{format_duration(total)}[/dim]"
            if elapsed is not None and total is not None
            else ""
        )
        console.print(f"{phase} ({pct}%, {left}){tail}")
    if nxt:
        console.print(f"[dim]next: {nxt}[/dim]")


def benchmark_command(
    ctx: typer.Context,
    requests: int = typer.Option(3, "--requests", min=1, help="Decode requests to time."),
    max_tokens: int = typer.Option(128, "--max-tokens", min=1, help="Output tokens per request."),
) -> None:
    """Measure the live endpoint's real end-to-end tok/s on the card you rented.

    `gpu recommend` prints a memory-bound *estimate* of decode speed; this is the
    measured number to hold it against. It is end-to-end (output tokens over wall
    time, so it includes prefill and the network hop), the mean of each request's
    own rate. Each request spends a little of the running machine's paid time.
    """
    context = get_context(ctx)
    try:
        payload = context.engine().benchmark(requests=requests, max_tokens=max_tokens)
    except JambuError as exc:
        handle(exc)
        return
    if context.json:
        print_json(payload)
        return
    console.print(
        f"measured {payload['tok_s']} tok/s end-to-end over {payload['requests']} "
        f"request(s) on {payload['model']} ({payload['total_output_tokens']} tokens in "
        f"{payload['total_seconds']}s, mean of per-request rates; includes prefill)"
    )
    est = payload.get("estimate_tok_s")
    if est:
        ratio = payload["tok_s"] / est if est else 0
        console.print(f"  recommend's estimate was ~{est} tok/s ({ratio:.0%} of it measured)")
    else:
        console.print("  compare against the tok/s `gpu recommend` estimated for this card")


def eta_command(ctx: typer.Context) -> None:
    """Report the boot phase and an estimate of the time left, without waiting."""
    context = get_context(ctx)
    try:
        payload = context.engine().eta()
    except JambuError as exc:
        handle(exc)
        return
    if context.json:
        print_json(payload)
        return
    _render_eta(payload)


def wait_command(
    ctx: typer.Context,
    ready: bool = typer.Option(
        False, "--ready", help="Wait until the model server answers (the default and only mode)."
    ),
    timeout: float = typer.Option(
        900.0, "--timeout", help="Give up after this many seconds and exit 3."
    ),
    interval: float = typer.Option(
        5.0, "--interval", help="Seconds between checks."
    ),
) -> None:
    """Block until the machine is ready (exit 0), the boot fails (exit 1), or
    the timeout passes (exit 3). Polls `gpu eta`, so it never holds a setup open."""
    context = get_context(ctx)
    try:
        engine = context.engine()
    except JambuError as exc:
        handle(exc)
        return
    start = time.time()
    while True:
        try:
            payload = engine.eta()
        except JambuError as exc:
            handle(exc)
            return
        phase = payload.get("phase")
        if payload.get("ready"):
            if context.json:
                print_json(payload)
            else:
                _render_eta(payload)
            return
        if payload.get("failed"):
            if context.json:
                print_json(payload)
            else:
                _render_eta(payload)
            raise typer.Exit(1)
        if phase in ("none", "stopped"):
            # Nothing is booting, and nothing starts on its own: do not hang.
            if context.json:
                print_json(payload)
            else:
                lead = "no machine to wait for" if phase == "none" else "the machine is stopped"
                console.print(
                    Text(f"{lead}; {payload.get('next') or 'run `gpu setup`.'}", style="yellow")
                )
            raise typer.Exit(3)
        remaining = timeout - (time.time() - start)
        if remaining <= 0:
            if context.json:
                print_json(payload)
            else:
                console.print(
                    Text(
                        f"timed out after {format_duration(timeout)} still in {phase}; the "
                        "machine may still come up - check `gpu eta` or `gpu status`.",
                        style="yellow",
                    )
                )
            raise typer.Exit(3)
        time.sleep(max(1.0, min(interval, remaining)))
