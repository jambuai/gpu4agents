"""`gpu gateway`: one local endpoint that routes to every project's machine.

    gpu gateway start        run the daemon in the foreground (what the unit runs)
    gpu gateway stop         stop the running daemon (by its pidfile)
    gpu gateway install      install + enable a systemd user service (auto-restart, boot-safe)
    gpu gateway uninstall    remove the service
    gpu gateway status       is it running, where it listens, and the project routes
    gpu gateway logs         journalctl for the service

One per-user daemon serves every project. Claude Code reaches a project's model
at ``http://HOST:PORT/<project>`` (set by `gpu claude`); the daemon strips the
``/<project>`` prefix, finds that project's gpu.yaml and current machine, and
forwards the rest. It reads only each project's gpu.yaml and .gpu/state.json, so
it needs no credentials in its environment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from ..core.config import GatewayConfig, load_config
from ..core.engine import Engine
from ..core.errors import JambuError
from ..core.provider_keys import provider_key_names
from ..core.sweep import ProjectRegistry
from ..gateway import EndpointSource, GatewayServer, ProjectRouter, adapter_names, get_adapter
from ..gateway import process as gw_process
from ..gateway import service as svc
from ._common import console, err_console, get_context, print_json

gateway_app = typer.Typer(help="Local gateway: one loopback endpoint that routes to every project.")


def _registered_routes() -> dict[str, Path]:
    """slug -> that project's gpu.yaml path, for every registered project."""
    out: dict[str, Path] = {}
    for config_path in ProjectRegistry().paths():
        try:
            out[svc.project_slug(config_path.parent)] = config_path
        except Exception:  # noqa: BLE001 - a bad registry entry must not break routing
            continue
    return out


def _resolve_project_dir(slug: str) -> Optional[Path]:
    return _registered_routes().get(slug)


def _build_route(config_path: Path):
    """(adapter, EndpointSource) for a project, or None when it has no config."""
    try:
        cfg = load_config(config_path)
    except JambuError:
        return None
    gw = cfg.gateway
    engine = Engine(cfg)
    ttl = max(5.0, gw.options.get("refresh_s", 60.0))
    source = EndpointSource(lambda: engine.connection(engine.store.load()), ttl=ttl)
    return (get_adapter(gw), source)


def _upstream_of(config_path: Path) -> Optional[str]:
    try:
        engine = Engine(load_config(config_path))
        return engine.connection(engine.store.load()).get("endpoint")
    except Exception:  # noqa: BLE001 - status must never fail on one project
        return None


def _listening(host: str, port: int) -> bool:
    return gw_process.gateway_kind(host, port) is not None


@gateway_app.command("start")
def start_command(
    ctx: typer.Context,
    listen: Optional[str] = typer.Option(
        None, "--listen", help="host:port for the daemon (default: the saved one, else 127.0.0.1:18090); saved."
    ),
) -> None:
    """Run the gateway daemon in the foreground (blocks). This is what the service runs."""
    context = get_context(ctx)
    # The daemon forwards to an already-resolved endpoint (a pure state read); it
    # needs no provider key. Drop any from this long-lived process's environment.
    import os as _os
    _keys = provider_key_names()
    for _name in list(_os.environ):
        if _name in _keys or any(_name.startswith(f"{_k}__") for _k in _keys):
            _os.environ.pop(_name, None)
    try:
        if listen:
            gw_process.set_user_listen(listen)
        host, port = gw_process.listen_host_port()
    except ValueError as exc:
        err_console.print(f"error: {exc}")
        raise typer.Exit(2) from exc
    router = ProjectRouter(_resolve_project_dir, _build_route, log=context.echo)
    try:
        server = GatewayServer(GatewayConfig(listen=f"{host}:{port}"), resolver=router, log=context.echo)
    except OSError as exc:
        err_console.print(f"error: cannot bind {host}:{port}: {exc}")
        raise typer.Exit(1) from exc
    gw_process.write_pidfile()
    try:
        server.serve_forever()
    finally:
        gw_process.clear_pidfile()


@gateway_app.command("stop")
def stop_command(ctx: typer.Context) -> None:
    """Stop the running gateway daemon."""
    context = get_context(ctx)
    result = gw_process.stop_gateway()
    if svc.is_installed() and result.get("was_running"):
        result["note"] = "a systemd unit is installed and may restart it; `gpu gateway uninstall` to stop for good"
    if context.json:
        print_json(result)
        return
    if not result["was_running"]:
        console.print("= no gateway was running")
    elif result["stopped"]:
        console.print(f"[red]-[/red] stopped gateway (pid {result['pid']})")
    else:
        console.print(f"! could not stop gateway (pid {result['pid']}): {result.get('error', 'still running')}")
    if result.get("note"):
        console.print(f"  [dim]{result['note']}[/dim]")


@gateway_app.command("install")
def install_command(ctx: typer.Context) -> None:
    """Install and enable the per-user daemon service (auto-restart, survives reboot)."""
    context = get_context(ctx)
    try:
        info = svc.install_service()
    except (JambuError, NotImplementedError) as exc:
        err_console.print(f"error: {exc}")
        raise typer.Exit(1) from exc
    if context.json:
        print_json(info)
        return
    console.print(f"[green]+[/green] wrote {info['file']}")
    for path in info.get("removed_legacy") or []:
        console.print(f"[red]-[/red] removed legacy per-project unit {path}")
    console.print("Enable it with:")
    console.print(f"  [cyan]{info['enable']}[/cyan]")


@gateway_app.command("uninstall")
def uninstall_command(ctx: typer.Context) -> None:
    """Remove the per-user daemon service."""
    context = get_context(ctx)
    info = svc.uninstall_service()
    if context.json:
        print_json(info)
        return
    for path in info["removed"]:
        console.print(f"[red]-[/red] removed {path}")
    console.print("Disable it with:")
    console.print(f"  [cyan]{info['disable']}[/cyan]")


@gateway_app.command("status")
def status_command(ctx: typer.Context) -> None:
    """Show whether the daemon is running, where it listens, and the project routes."""
    context = get_context(ctx)
    host, port = gw_process.listen_host_port()
    kind = gw_process.gateway_kind(host, port)
    routes = [
        {"project": slug, "dir": str(config_path.parent), "upstream_endpoint": _upstream_of(config_path)}
        for slug, config_path in sorted(_registered_routes().items())
    ]
    payload = {
        "listen": f"{host}:{port}",
        "pid": gw_process.running_pid(),
        "installed": svc.is_installed(),
        "listening": kind is not None,
        "kind": kind,  # "multiplex", "single" (a legacy daemon), or None
        "routes": routes,
        "adapters_available": adapter_names(),
    }
    if context.json:
        print_json(payload)
        return
    console.print(f"listen       http://{host}:{port}")
    console.print(f"pid          {payload['pid'] if payload['pid'] is not None else '(not running)'}")
    console.print(f"installed    {payload['installed']}")
    console.print(f"listening    {payload['listening']}")
    if kind == "single":
        console.print("[yellow]![/yellow]   a legacy single-project daemon holds this port; `gpu gateway stop` then restart")
    if routes:
        console.print("routes:")
        for r in routes:
            console.print(f"  /{r['project']}  ->  {r['upstream_endpoint'] or '(none - run gpu setup)'}  [{r['dir']}]")
    else:
        console.print("routes       (none registered - run gpu setup in a project)")


@gateway_app.command("logs")
def logs_command(ctx: typer.Context) -> None:
    """Print the journalctl command for the gateway service (its logs)."""
    get_context(ctx)
    console.print(f"  [cyan]journalctl --user -u {svc.unit_name()}.service -f[/cyan]")
