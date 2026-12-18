"""`gpu dashboard`: a host-wide status web UI, control-enabled by default.

    gpu dashboard start       run the dashboard in the foreground (what the service runs)
    gpu dashboard install     install + enable a systemd user service (auto-restart, boot-safe)
    gpu dashboard uninstall   remove the service
    gpu dashboard status       is it installed / listening
    gpu dashboard logs         journalctl for the service

The dashboard reads local state (the project registry + each project's
.gpu/state.json) and probes endpoint reachability. With dashboard.control_enabled
(true unless you set it to false in gpu.yaml) it also runs the `gpu` CLI:
`gpu --json ls` on every state refresh (which calls the provider, to mark
ghosts), gpu setup/stop/destroy/lock for control actions, and gpu login/
providers switch for the providers panel — so that CLI needs provider
credentials. Bound to 127.0.0.1 by default; a non-loopback bind requires a
token (generated on install) unless dashboard.token_required_off_loopback is
false — every mutating action still needs confirm: true in its own request,
whether or not a token is set.
"""

from __future__ import annotations

import os
import secrets
import time
from pathlib import Path
from typing import Optional

import typer

from ..core.config import load_config
from ..core.durations import parse_duration
from ..core.errors import JambuError
from ..core.sweep import ProjectRegistry
from ..dashboard import ops
from ..dashboard.auth import TokenGate
from ..dashboard.collect import live_project_paths, project_snapshots, reconcile, select_instances
from ..dashboard.probe import ReachabilityWatch
from ..dashboard.server import DashboardServer
from ..dashboard import service as svc
from ._common import console, err_console, get_context, print_json

dashboard_app = typer.Typer(help="Control-plane web UI: every GPU, proxy and service this host sees (control-enabled by default; set dashboard.control_enabled: false for read-only).")

_LOOPBACK = {"127.0.0.1", "localhost", "::1", ""}


def _project_paths(context) -> list[Path]:
    paths = list(ProjectRegistry().paths())
    own = getattr(context, "config_path", None)
    if own:
        own = Path(own)
        if own not in paths:
            paths.append(own)
    return paths


def _project_index(context) -> dict:
    """Map each real project's name to its directory, this project first.

    Only configs that still exist on disk are included (dead registry entries
    are dropped), and the dashboard's own project is listed first so it is the
    sensible default target for rent/control — not whatever sorts first.
    """
    try:
        own_name = Path(context.config().project_dir).name
    except Exception:  # noqa: BLE001 - no loadable project is fine
        own_name = None
    index: dict[str, str] = {}
    for p in live_project_paths(_project_paths(context)):
        index[p.parent.name] = str(p.parent)
    # reorder: this project first, so it is the default rent/control target
    if own_name and own_name in index:
        index = {own_name: index[own_name],
                 **{k: v for k, v in index.items() if k != own_name}}
    return index


def _dir_controllable(directory: Optional[str]) -> bool:
    """Whether the project at `directory` allows dashboard control, read live
    from its own gpu.yaml `dashboard.control_enabled`.

    The dashboard is host-wide and its control actions can target any project,
    but `dashboard.control_enabled` is a per-project setting: an endpoint that
    sets it false means "no web UI mutates me", regardless of which project's
    config the dashboard was started from. Fails closed on everything — no
    directory, or any error reading its config — so a project whose intent we
    cannot read is never mutated.
    """
    if not directory:
        return False
    try:
        return bool(load_config(start=Path(directory)).dashboard.control_enabled)
    except Exception:  # noqa: BLE001 - can't read its intent -> refuse to mutate it
        return False


def _state_provider(context, with_creds: bool):
    """Build the host-wide state. With credentials, reconcile local state
    against the provider's live instance list so a ghost (a project whose
    state.json still names a dead instance) is marked gone, not shown running.
    """
    def provider() -> dict:
        projects = project_snapshots(_project_paths(context), time.time())
        live = ops.live_ids() if with_creds else None
        reconcile(projects, live)
        return {"instances": select_instances(projects), "projects": projects, "proxies": []}

    return provider


def _token_file(project_dir: Path) -> Path:
    return Path(project_dir) / ".gpu" / "dashboard.token"


def _read_token(cfg, project_dir: Optional[Path]) -> Optional[str]:
    token = cfg.options.get("token") or os.environ.get("GPU_DASHBOARD_TOKEN")
    if token:
        return token
    if project_dir:
        tf = _token_file(project_dir)
        if tf.is_file():
            return tf.read_text().strip() or None
    return None


def _build_actions(context) -> dict:
    """Control actions, each targeting the named project by its own directory
    via the `gpu` CLI (so every provider works and the action runs the exact
    terminal code path). A project the host does not know raises, which the
    server turns into a 409. Enabling control means the service process shells
    `gpu setup/stop/destroy` and therefore needs provider credentials.
    """
    def _dir_for(body: dict) -> str:
        name = body.get("project")
        d = _project_index(context).get(name)
        if not d:
            raise RuntimeError(f"unknown project {name!r}")
        return d

    def restart_proxy(body: dict) -> dict:
        import subprocess

        from ..gateway import service as gw_svc

        _dir_for(body)  # validate the project exists (409 if not)
        # One per-user gateway daemon serves every project; restarting it reloads
        # all routes, this project's included.
        unit = gw_svc.unit_name() + ".service"
        subprocess.run(["systemctl", "--user", "restart", unit], check=True)
        return {"restarted": unit}

    return {
        "stop": lambda b: ops.stop(_dir_for(b)),
        "destroy": lambda b: ops.destroy(_dir_for(b)),
        "lock": lambda b: ops.lock(_dir_for(b)),
        "rent": lambda b: ops.rent(_dir_for(b), b.get("offer_id")),
        "restart-proxy": restart_proxy,
        "switch-provider": lambda b: ops.switch_provider(
            _dir_for(b), b.get("provider"), b.get("profile"), bool(b.get("force"))
        ),
    }


def _build_account_actions() -> dict:
    """Account-wide actions: no project, since ~/.gpu/credentials is one
    account for the whole host. Kept separate from `_build_actions` (which
    all target a project's own directory) rather than forcing a project onto
    something that semantically has none.
    """
    return {
        "login": lambda b: ops.save_credential(b.get("provider"), b.get("key") or ""),
    }


@dashboard_app.command("start")
def start_command(ctx: typer.Context) -> None:
    """Run the dashboard in the foreground (blocks). This is what the service runs."""
    context = get_context(ctx)
    cfg = context.config().dashboard
    host, port = cfg.listen_host_port
    with_creds = cfg.control_enabled
    provider = _state_provider(context, with_creds)
    gate = TokenGate(_read_token(cfg, context.config().project_dir))
    watch = ReachabilityWatch(
        interval_s=parse_duration(cfg.watch_interval) or 15.0,
        history_s=parse_duration(cfg.history) or 1200.0,
    )
    watch.start(lambda: [r["endpoint"] for r in provider()["projects"] if r.get("endpoint")])
    actions = project_dirs = logs_fn = offers_fn = providers_fn = account_actions = None
    project_controllable = None
    if cfg.control_enabled:
        actions = _build_actions(context)
        account_actions = _build_account_actions()
        project_dirs = _project_index(context)
        # Each action still honours the TARGET project's own control_enabled,
        # read live from its gpu.yaml, reusing this one name->dir snapshot (so
        # the 409 known-project check and the 403 control check never diverge).
        project_controllable = lambda name: _dir_controllable(project_dirs.get(name))  # noqa: E731
        logs_fn = lambda project: ops.logs(_project_index(context).get(project, "."))  # noqa: E731
        # offers/providers match the selected project's own requirements (run in its dir)
        offers_fn = lambda project: ops.offers(  # noqa: E731
            cwd=_project_index(context).get(project) if project else None)
        providers_fn = lambda project: ops.providers_status(  # noqa: E731
            cwd=_project_index(context).get(project) if project else None)
        context.echo("! dashboard.control_enabled is true: live control (rent/stop/destroy/lock, connecting/switching providers) — each action needs confirm, plus the token if one is configured")
    if not cfg.enabled:
        context.echo("! dashboard.enabled is false in gpu.yaml; starting anyway because you asked")
    try:
        server = DashboardServer(cfg, provider, watch, gate, log=context.echo,
                                 actions=actions, project_dirs=project_dirs,
                                 logs_fn=logs_fn, offers_fn=offers_fn,
                                 providers_fn=providers_fn, account_actions=account_actions,
                                 project_controllable=project_controllable)
    except (OSError, ValueError) as exc:
        err_console.print(f"error: {exc}")
        raise typer.Exit(1) from exc
    server.serve_forever()


@dashboard_app.command("install")
def install_command(ctx: typer.Context) -> None:
    """Install and enable a systemd user service (auto-restart, survives reboot)."""
    context = get_context(ctx)
    project_dir = context.config().project_dir
    cfg = context.config().dashboard
    host, _ = cfg.listen_host_port
    try:
        info = svc.install_service(project_dir)
    except (JambuError, NotImplementedError) as exc:
        err_console.print(f"error: {exc}")
        raise typer.Exit(1) from exc
    new_token = None
    if host not in _LOOPBACK and _read_token(cfg, project_dir) is None:
        new_token = secrets.token_urlsafe(24)
        tf = _token_file(project_dir)
        tf.parent.mkdir(parents=True, exist_ok=True)
        tf.write_text(new_token)
        os.chmod(tf, 0o600)
    if context.json:
        print_json({**info, "token_generated": new_token is not None})
        return
    console.print(f"[green]+[/green] wrote {info['file']}")
    if new_token:
        console.print(f"[yellow]![/yellow] non-loopback bind: generated access token (shown once):")
        console.print(f"  [cyan]{new_token}[/cyan]")
        console.print(f"  stored at {_token_file(project_dir)} (chmod 600); reach the page with ?token=…")
    console.print("Enable it with:")
    console.print(f"  [cyan]{info['enable']}[/cyan]")


@dashboard_app.command("uninstall")
def uninstall_command(ctx: typer.Context) -> None:
    """Remove the systemd user service for this project."""
    context = get_context(ctx)
    info = svc.uninstall_service(context.config().project_dir)
    if context.json:
        print_json(info)
        return
    for path in info["removed"]:
        console.print(f"[red]-[/red] removed {path}")
    console.print("Disable it with:")
    console.print(f"  [cyan]{info['disable']}[/cyan]")


@dashboard_app.command("status")
def status_command(ctx: typer.Context) -> None:
    """Show whether the dashboard is installed and listening."""
    import http.client

    context = get_context(ctx)
    cfg = context.config().dashboard
    host, port = cfg.listen_host_port
    installed = svc.is_installed(context.config().project_dir)
    listening = False
    try:
        conn = http.client.HTTPConnection(host if host not in ("", "0.0.0.0") else "127.0.0.1", port, timeout=2)
        conn.request("HEAD", "/")
        listening = conn.getresponse().status < 500
        conn.close()
    except OSError:
        listening = False
    payload = {"installed": installed, "listening": listening, "listen": cfg.listen}
    if context.json:
        print_json(payload)
        return
    console.print(f"installed    {installed}")
    console.print(f"listening    {listening}  ({cfg.listen})")


@dashboard_app.command("logs")
def logs_command(ctx: typer.Context) -> None:
    """Print the journalctl command for the dashboard service (its logs)."""
    context = get_context(ctx)
    name = svc.unit_name(context.config().project_dir)
    console.print(f"  [cyan]journalctl --user -u {name}.service -f[/cyan]")
