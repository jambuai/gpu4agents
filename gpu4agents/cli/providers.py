"""`gpu providers` - capability matrix (spec section 7), and `gpu providers new`."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.table import Table
from rich.text import Text

from ..core.credentials import CredentialResolver
from ..core.errors import ConfigError, JambuError
from ..providers import scaffold
from ..providers.registry import load_builtin_providers
from ._common import fmt_money, get_context, handle, print_json

providers_app = typer.Typer(
    help="List GPU providers, or start an adapter for a new one.",
    invoke_without_command=True,
)


@providers_app.callback()
def providers_callback(ctx: typer.Context) -> None:
    """List available providers and what each one can do.

    Vast.ai, RunPod and Lambda are built in. Any other provider plugs in through the provider
    contract: `gpu providers new NAME` writes the adapter to fill in.
    """
    if ctx.invoked_subcommand is None:
        providers_command(ctx)


@providers_app.command("ls")
def ls_command(ctx: typer.Context) -> None:
    """List providers, the credentials each needs, and whether each is connected.

    Same output as `gpu providers`. A host app reads `gpu --json providers ls`
    to learn which credential env vars to pass without hardcoding vendor names:
    each row carries `name`, `required_credentials` and `connected`.
    """
    providers_command(ctx)


@providers_app.command("new")
def new_command(
    ctx: typer.Context,
    name: str = typer.Argument(..., help="Short provider name, e.g. runpod or lambda."),
    display_name: str = typer.Option("", "--display-name", help="Human name, e.g. RunPod."),
    directory: Optional[Path] = typer.Option(
        None, "--dir", help="Project directory (default: the gpu.yaml's, else the current one)."
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing adapter file."),
) -> None:
    """Write gpu_providers/NAME.py, an adapter skeleton for a provider gpu does not ship.

    Fill in its methods from the provider's API docs, then select it in
    gpu.yaml with provider.name and provider.plugin.
    """
    context = get_context(ctx)
    try:
        if directory is None:
            try:
                directory = context.config().project_dir
            except ConfigError:
                directory = Path.cwd()
        path = scaffold.write_template(name, directory, display_name, force)
    except JambuError as exc:
        handle(exc)
        return
    result = {
        "path": str(path),
        "provider": {"name": name, "plugin": scaffold.plugin_spec(name)},
        "next": [
            f"replace every todo(...) in {path} with calls to the provider's API",
            f"gpu.yaml: gpu_runtime.provider.name: {name} and plugin: {scaffold.plugin_spec(name)}",
            f"gpu login --provider {name}",
            "gpu validate, then gpu offers (rents nothing)",
        ],
    }
    if context.json:
        print_json(result)
        return
    from ._common import console

    console.print(Text(f"+ wrote {path}", style="green"))
    console.print("  next:")
    for step in result["next"]:
        console.print(f"  - {step}")


@providers_app.command("switch")
def switch_command(
    ctx: typer.Context,
    name: str = typer.Argument(..., help="Provider to switch to, e.g. runpod or lambda."),
    profile: Optional[str] = typer.Option(
        None, "--profile", help="Also set provider.profile (default: leave it as it is)."
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Switch even though the current provider's instance state could not be checked.",
    ),
) -> None:
    """Point gpu.yaml at another provider: one edit instead of a hand YAML change.

    Refuses if the provider gpu.yaml names today still has a live instance
    (anything but none/stopped/destroyed) - `gpu destroy` or `gpu stop` it
    first, switching providers does not move a running machine. Does not
    rent anything; run `gpu validate` then `gpu setup` on the new provider
    afterward.
    """
    context = get_context(ctx)
    registry = load_builtin_providers()
    try:
        config = context.config()
    except JambuError as exc:
        handle(exc)
        return
    try:
        target_cls = registry.get_class(name)
    except JambuError as exc:
        handle(exc)
        return

    resolver = CredentialResolver(config.project_dir, profile=profile or config.provider.profile)
    missing = [n for n in target_cls.required_credentials if not resolver.get(n)]
    if missing:
        handle(
            ConfigError(
                f"{target_cls.display_name} is not connected yet ({', '.join(missing)} not "
                f"found). In your own terminal, run `gpu login --provider {target_cls.name}`, "
                "then gpu providers switch again"
            )
        )
        return

    if config.provider.name != target_cls.name:
        try:
            state = context.engine().status()
        except Exception as exc:  # any failure to check is a reason to be careful, not to crash
            if not force:
                handle(
                    ConfigError(
                        f"couldn't check {config.provider.name} for a live instance ({exc}); "
                        "run `gpu status` yourself first, or pass --force to switch anyway"
                    )
                )
                return
            state = None
        live = state is not None and state["state"] not in ("none", "stopped", "destroyed", "failed")
        if live and not force:
            handle(
                ConfigError(
                    f"gpu.yaml still points at a {state['state']} {config.provider.name} instance "
                    f"({state['instance_id']}); gpu destroy (or gpu stop) it first - switching "
                    "providers never moves a running machine. --force switches anyway (the old "
                    "instance keeps running, un-tracked by this project, until you clean it up by hand)"
                )
            )
            return

    from ..core.config import patch_provider

    text = config.source_path.read_text()
    patched = patch_provider(text, target_cls.name, profile)
    config.source_path.write_text(patched)

    result = {
        "from": config.provider.name,
        "to": target_cls.name,
        "path": str(config.source_path),
        "next": ["gpu validate", "gpu offers", "gpu setup"],
    }
    if context.json:
        print_json(result)
        return
    from ._common import console

    console.print(Text(f"+ {config.provider.name} -> {target_cls.name}", style="green"))
    console.print(f"  wrote {config.source_path}")
    console.print("  next: gpu validate, then gpu offers / gpu setup")


@providers_app.command("offers")
def offers_across_command(
    ctx: typer.Context,
    limit: int = typer.Option(5, "--limit", "-n", help="How many offers to show per provider."),
) -> None:
    """Compare matching capacity and price across every connected provider.

    Reads the same compute requirements (GPU, VRAM, CUDA) gpu.yaml already
    has for the selected provider and asks every other *configured*
    provider the same question, so you can see where the cheapest matching
    card is before `gpu providers switch`. Informational only - pin a price
    with `gpu offers` (and `gpu setup --offer`) on whichever provider you
    pick; an id here may not mean the same card on another provider.
    """
    context = get_context(ctx)
    registry = load_builtin_providers()
    try:
        engine = context.engine()
    except JambuError as exc:
        handle(exc)
        return
    spec = engine.build_spec()

    rows: list[dict] = []
    skipped: list[str] = []
    for provider_cls in registry.classes():
        if not provider_cls.capabilities.pricing_query:
            skipped.append(f"{provider_cls.name}: doesn't support pricing queries")
            continue
        resolver = CredentialResolver(engine.config.project_dir, profile=engine.config.provider.profile)
        missing = [n for n in provider_cls.required_credentials if not resolver.get(n)]
        if missing:
            skipped.append(
                f"{provider_cls.name}: not connected ({', '.join(missing)} not found; "
                f"gpu login --provider {provider_cls.name})"
            )
            continue
        provider = provider_cls(engine.config, resolver)
        try:
            offers = provider.find_offers(spec, limit=limit)
        except Exception as exc:  # a broken/unreachable provider must not sink the comparison
            skipped.append(f"{provider_cls.name}: {exc}")
            continue
        for offer in offers:
            rows.append(
                {
                    "provider": provider_cls.name,
                    "id": offer.id,
                    "gpu": offer.gpu_name,
                    "count": offer.gpu_count,
                    "vram_gb": offer.gpu_vram_gb,
                    "hourly_cost_usd": offer.hourly_cost_usd,
                    "region": offer.region,
                }
            )
    rows.sort(key=lambda r: r["hourly_cost_usd"])

    if context.json:
        print_json({"offers": rows, "skipped": skipped})
        return

    from ._common import console

    if not rows:
        console.print(Text("no matching offers on any connected provider", style="yellow"))
    else:
        table = Table(title="Offers across providers", title_justify="left")
        for column in ("PROVIDER", "OFFER", "GPU", "N", "VRAM", "$/H", "REGION"):
            table.add_column(column)
        for row in rows:
            table.add_row(
                row["provider"],
                row["id"],
                row["gpu"],
                str(row["count"]),
                f"{row['vram_gb']:.0f} GB",
                fmt_money(row["hourly_cost_usd"]) or "-",
                row["region"] or "-",
            )
        console.print(table)
        console.print(Text("  gpu providers switch <provider>, then gpu offers to pin a price", style="dim"))
    for note in skipped:
        console.print(Text(f"  {note}", style="dim"))


def providers_command(ctx: typer.Context) -> None:
    """List available providers and what each one can do."""
    context = get_context(ctx)
    registry = load_builtin_providers()

    try:
        config = context.config()
        project_dir = config.project_dir
        profile = config.provider.profile
        selected = config.provider.name
    except ConfigError:
        config = None
        project_dir = None
        profile = "default"
        selected = None
    if config is not None:
        try:
            registry.class_for(config)  # a plugin adapter joins the list
        except ConfigError as exc:
            handle(exc)

    resolver = CredentialResolver(project_dir, profile=profile)
    rows = []
    for provider_cls in registry.classes():
        missing = [n for n in provider_cls.required_credentials if not resolver.get(n)]
        rows.append(
            {
                "provider": provider_cls.name,
                "name": provider_cls.name,
                "display_name": provider_cls.display_name,
                "selected": provider_cls.name == selected,
                "status": "configured" if not missing else "unavailable",
                "connected": not missing,
                "missing_credentials": missing,
                "required_credentials": list(provider_cls.required_credentials),
                "capabilities": dict(provider_cls.capabilities.__dict__),
            }
        )

    if context.json:
        print_json({"providers": rows})
        return

    table = Table(title="Providers", title_justify="left")
    table.add_column("PROVIDER")
    table.add_column("STATUS")
    table.add_column("GPU")
    table.add_column("STOP")
    table.add_column("DESTROY")
    table.add_column("SSH")
    table.add_column("PORTS")
    table.add_column("SPOT")
    table.add_column("PRICING")
    for row in rows:
        caps = row["capabilities"]
        name = Text(row["provider"] + (" *" if row["selected"] else ""))
        status = Text(
            row["status"],
            style="green" if row["status"] == "configured" else "yellow",
        )
        table.add_row(
            name,
            status,
            _yn(caps["gpu_selection"]),
            _yn(caps["stop"]),
            _yn(caps["destroy"]),
            _yn(caps["ssh"]),
            _yn(caps["public_ports"]),
            _yn(caps["spot_instances"]),
            _yn(caps["pricing_query"]),
        )
    from ._common import console

    console.print(table)
    for row in rows:
        if row["missing_credentials"]:
            console.print(
                Text(
                    f"  {row['provider']}: not connected; run `gpu login --provider {row['provider']}` "
                    "in your terminal",
                    style="yellow",
                )
            )
    if selected:
        console.print(Text(f"  * selected in gpu.yaml ({selected})", style="dim"))
    console.print(Text("  another provider: gpu providers new NAME", style="dim"))


def _yn(value: bool) -> str:
    return "yes" if value else "no"
