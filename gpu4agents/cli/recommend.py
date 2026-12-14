"""`gpu recommend` - size a card for an agentic workload and pick the cheapest offer.

Weights + KV cache (context x concurrent agents) decide the VRAM; the offers
come from the same path as `gpu offers`. The sizing and selection live in
`build_recommendation`, a pure function, so they test without a network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import typer
from rich.text import Text

from ..core.agentic_sizing import kv_cache_gb
from ..core.credentials import CredentialResolver
from ..core.errors import ConfigError, JambuError
from ..core.model_inspect import _BYTES_PER_DTYPE, inspect_model
from ._common import console, get_context, handle, print_json

# Approximate bytes per parameter of common GGUF quants (bits-per-weight / 8).
_GGUF_BYTES_PER_PARAM: dict[str, float] = {
    "q8_0": 1.06, "q6_k": 0.82, "q5_k": 0.69, "q5_0": 0.69, "q5_1": 0.75,
    "q4_k": 0.60, "q4_0": 0.56, "q4_1": 0.63, "iq4": 0.56,
    "q3_k": 0.46, "iq3": 0.43, "q2_k": 0.34, "iq2": 0.31, "iq1": 0.21,
    "f16": 2.0, "bf16": 2.0, "f32": 4.0,
}


def quant_bytes_per_param(quant: str) -> Optional[float]:
    key = quant.lower().replace("-", "_")
    if key in _GGUF_BYTES_PER_PARAM:
        return _GGUF_BYTES_PER_PARAM[key]
    # longest-prefix match: Q4_K_M, Q4_K_XL -> q4_k; IQ4_XS -> iq4
    for prefix in sorted(_GGUF_BYTES_PER_PARAM, key=len, reverse=True):
        if key.startswith(prefix):
            return _GGUF_BYTES_PER_PARAM[prefix]
    return _BYTES_PER_DTYPE.get(key)


def _is_gguf_quant(quant: Optional[str]) -> bool:
    return bool(quant) and quant_bytes_per_param(quant) is not None


def _offer_row(o: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": o["id"], "gpu": o["gpu"], "vram_gb": o["vram_gb"],
        "hourly_cost_usd": o["hourly_cost_usd"], "region": o.get("region"),
    }


def build_recommendation(
    inspection,
    *,
    model: str,
    context: int,
    agents: int,
    quant: Optional[str],
    offers: list[dict[str, Any]],
    budget: Optional[float],
    engine: Optional[str] = None,
) -> dict[str, Any]:
    """Size the VRAM and choose the cheapest fitting offer within ``budget``."""
    gguf = _is_gguf_quant(quant)
    engine = engine or ("llama" if gguf else "vllm")

    weight_override = None
    weight_gb = inspection.weight_gb
    if gguf:
        bpp = quant_bytes_per_param(quant)
        if inspection.total_params:
            weight_override = inspection.total_params * bpp / 1e9
            weight_gb = weight_override

    needed = inspection.agentic_min_vram_gb(context, agents, weight_gb_override=weight_override)
    if needed is None:
        raise ConfigError(
            f"cannot size '{model}': the repo lacks parameter count or attention "
            "dimensions (layers, kv heads, head dim). Try a safetensors repo, or "
            "set compute.gpu.min_vram_gb by hand."
        )
    kv_gb = kv_cache_gb(
        inspection.n_hidden_layers, inspection.n_kv_heads, inspection.head_dim,
        context, agents,
    )

    fitting = [o for o in offers if o["vram_gb"] >= needed]
    affordable = [o for o in fitting if budget is None or o["hourly_cost_usd"] <= budget]
    best = min(affordable, key=lambda o: o["hourly_cost_usd"]) if affordable else None

    out: dict[str, Any] = {
        "model": model, "engine": engine, "quant": quant,
        "context": context, "agents": agents,
        "weights_gb": round(weight_gb, 2) if weight_gb else None,
        "kv_cache_gb": round(kv_gb, 2),
        "vram_needed_gb": needed,
        "fits": best is not None,
        "offer": _offer_row(best) if best else None,
        "reason": "",
        "suggestions": [],
    }
    if best:
        return out

    cap = f"US${budget:g}/h" if budget is not None else "o teto"
    if fitting:  # exists, but over budget
        cheapest = min(fitting, key=lambda o: o["hourly_cost_usd"])
        out["reason"] = (
            f"nenhuma oferta <= {cap} atende {needed} GB; a mais barata que atende "
            f"custa US${cheapest['hourly_cost_usd']:g}/h"
        )
    else:
        out["reason"] = (
            f"nenhuma oferta {'<= ' + cap + ' ' if budget is not None else ''}atende {needed} GB"
        )

    out["suggestions"] = _suggestions(
        inspection, weight_gb, context, agents, offers, budget, fitting
    )
    return out


def _suggestions(inspection, weight_gb, context, agents, offers, budget, fitting) -> list[str]:
    pool = [o for o in offers if budget is None or o["hourly_cost_usd"] <= budget] or offers
    out: list[str] = []
    if pool and weight_gb:
        biggest = max(o["vram_gb"] for o in pool)
        room_gb = biggest * 0.90 - 2.0 - weight_gb
        per_token_gb = kv_cache_gb(
            inspection.n_hidden_layers, inspection.n_kv_heads, inspection.head_dim, 1, 1
        )
        tokens = int(room_gb / per_token_gb) if room_gb > 0 else 0
        if tokens >= agents:
            out.append(
                f"reduzir contexto para ate {tokens // agents} tokens com {agents} "
                f"agente(s) (maior oferta: {biggest:g} GB)"
            )
        else:
            out.append(f"reduzir contexto (nem 1 token por agente cabe em {biggest:g} GB com estes pesos)")
        if tokens >= context:
            out.append(f"reduzir agentes para {max(1, tokens // context)} com contexto {context}")
        else:
            out.append("reduzir agentes (contexto desejado nao cabe nem com 1 agente na maior oferta)")
    else:
        out.append("reduzir contexto")
        out.append("reduzir agentes")
    out.append("usar quant menor (ex.: Q4_K_M no lugar de Q8_0) para liberar VRAM dos pesos")
    if fitting:
        cheapest = min(fitting, key=lambda o: o["hourly_cost_usd"])
        out.append(
            f"subir o teto de custo para US${cheapest['hourly_cost_usd']:g}/h "
            f"({cheapest['gpu']}, {cheapest['vram_gb']:g} GB)"
        )
    else:
        out.append("subir o teto de custo (nenhuma oferta listada tem VRAM suficiente)")
    return out


def recommend_command(
    ctx: typer.Context,
    model: str = typer.Option(..., "--model", help="HuggingFace repo id to size."),
    context_length: int = typer.Option(32768, "--context", help="Tokens of context per agent."),
    agents: int = typer.Option(1, "--agents", help="Concurrent agents (sequences)."),
    quant: Optional[str] = typer.Option(None, "--quant", help="GGUF quant, e.g. Q4_K_M."),
    engine_opt: Optional[str] = typer.Option(
        None, "--engine", help="llama or vllm (default: llama with a GGUF --quant, else vllm)."
    ),
    budget_opt: Optional[float] = typer.Option(
        None, "--budget", help="Max US$/hour (default: budget.max_hourly_cost_usd in gpu.yaml)."
    ),
    json_flag: bool = typer.Option(False, "--json", help="Machine-readable output on stdout."),
    hf_token_env: str = typer.Option("HF_TOKEN", "--hf-token-env", help="Env var with a HF token."),
) -> None:
    """Size VRAM for model + context + concurrency and pick the cheapest fitting offer."""
    context = get_context(ctx)
    as_json = json_flag or context.json
    try:
        if context_length < 1 or agents < 1:
            raise ConfigError("--context and --agents must be >= 1")
        token = CredentialResolver(Path.cwd()).get(hf_token_env)
        insp = inspect_model(model, token=token)
        gguf = _is_gguf_quant(quant)
        override = (
            insp.total_params * quant_bytes_per_param(quant) / 1e9
            if gguf and insp.total_params else None
        )
        needed = insp.agentic_min_vram_gb(context_length, agents, weight_gb_override=override)
        if needed is None:
            raise ConfigError(
                f"cannot size '{model}': missing parameter count or attention dimensions"
            )
        eng = context.engine()
        cfg = eng.config
        budget = budget_opt if budget_opt is not None else cfg.budget.max_hourly_cost_usd
        # Search by the agentic need, without the config's own VRAM floor or cost
        # cap, so a "no fit" can name the card that would fit if the cap rose.
        cfg.compute.gpu.min_vram_gb = int(needed)
        cfg.budget.max_hourly_cost_usd = None
        rows = eng.offers(limit=200)
        result = build_recommendation(
            insp, model=model, context=context_length, agents=agents, quant=quant,
            offers=rows, budget=float(budget) if budget is not None else None,
            engine=engine_opt,
        )
    except JambuError as exc:
        handle(exc)
        return

    if as_json:
        print_json(result)
        return
    console.print(
        f"[bold]{model}[/bold] ({result['engine']}"
        + (f", {quant}" if quant else "") + f") context {context_length} x {agents} agent(s)"
    )
    console.print(
        f"  weights {result['weights_gb']} GB + KV cache {result['kv_cache_gb']} GB "
        f"-> {result['vram_needed_gb']} GB VRAM"
    )
    if result["fits"]:
        o = result["offer"]
        console.print(Text(
            f"  fits: {o['gpu']} {o['vram_gb']:g} GB at ${o['hourly_cost_usd']:g}/h "
            f"(offer {o['id']}, {o['region'] or '-'})", style="green"))
    else:
        console.print(Text(f"  no fit: {result['reason']}", style="red"))
        for s in result["suggestions"]:
            console.print(f"    - {s}")
