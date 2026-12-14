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

import inspect as _pyinspect

from ..core.agentic_sizing import agentic_vram_gb, kv_cache_gb
from ..core.credentials import CredentialResolver
from ..core.errors import ConfigError, JambuError
from ..core.model_inspect import _BYTES_PER_DTYPE, inspect_model
from ._common import console, get_context, handle, print_json

# Approximate bytes per parameter of common GGUF quants (bits-per-weight / 8).
_GGUF_BYTES_PER_PARAM: dict[str, float] = {
    "q8_0": 1.06, "q6_k": 0.82, "q5_k": 0.69, "q5_0": 0.69, "q5_1": 0.75,
    "q4_k": 0.60, "q4_0": 0.56, "q4_1": 0.63, "iq4": 0.56,
    "q3_k": 0.46, "iq3": 0.43, "q2_k": 0.34, "iq2": 0.31, "iq1": 0.21,
}


_ENGINES = ("llama", "vllm")


def gguf_bytes_per_param(quant: Optional[str]) -> Optional[float]:
    """Bytes/param for a GGUF quant only (Q4_K_M, IQ4_XS, ...); None otherwise."""
    if not quant:
        return None
    key = quant.lower().replace("-", "_")
    if key in _GGUF_BYTES_PER_PARAM:
        return _GGUF_BYTES_PER_PARAM[key]
    # longest-prefix match: Q4_K_M, Q4_K_XL -> q4_k; IQ4_XS -> iq4
    for prefix in sorted(_GGUF_BYTES_PER_PARAM, key=len, reverse=True):
        if key.startswith(prefix):
            return _GGUF_BYTES_PER_PARAM[prefix]
    return None


def quant_bytes_per_param(quant: Optional[str]) -> Optional[float]:
    """GGUF quant table first, then dtype quants (awq, gptq, fp8, int4, ...)."""
    if not quant:
        return None
    gguf = gguf_bytes_per_param(quant)
    if gguf is not None:
        return gguf
    return _BYTES_PER_DTYPE.get(quant.lower().replace("-", "_"))


def _is_gguf_quant(quant: Optional[str]) -> bool:
    return gguf_bytes_per_param(quant) is not None


_SIZING_DEFAULTS = {
    k: v.default for k, v in _pyinspect.signature(agentic_vram_gb).parameters.items()
    if k in ("util", "overhead_gb")
}


def size_vram(
    inspection, context: int, agents: int, quant: Optional[str],
    params_billions: Optional[float] = None,
) -> tuple[int, float]:
    """(vram_needed_gb, weight_gb). Raises ConfigError when it cannot be sized."""
    total = int(params_billions * 1e9) if params_billions else inspection.total_params
    if not total:
        gguf = ((getattr(inspection, "hf_api", None) or {}).get("gguf") or {}).get("total")
        total = int(gguf) if gguf else None
    bpp = quant_bytes_per_param(quant)
    if bpp is None:
        bpp = inspection.bytes_per_param
    override = None
    if total and bpp and (quant_bytes_per_param(quant) is not None or params_billions
                          or not inspection.weight_gb):
        override = total * bpp / 1e9
    needed = inspection.agentic_min_vram_gb(context, agents, weight_gb_override=override)
    weight_gb = override if override is not None else inspection.weight_gb
    if needed is None or not weight_gb:
        if total and bpp is None:
            raise ConfigError(
                f"cannot size '{inspection.repo_id}': the weight dtype is unknown. Also "
                "pass --quant (e.g. Q4_K_M) so the weight size can be computed."
            )
        raise ConfigError(
            f"cannot size '{inspection.repo_id}': the repo has no parameter count "
            "(GGUF repos usually have no safetensors metadata) or attention "
            "dimensions. Pass --params-billions <N> (e.g. 7.6), or set "
            "compute.gpu.min_vram_gb by hand."
        )
    return needed, weight_gb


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
    params_billions: Optional[float] = None,
) -> dict[str, Any]:
    """Size the VRAM and choose the cheapest fitting offer within ``budget``."""
    if engine is not None and engine not in _ENGINES:
        raise ConfigError(f"--engine must be one of: {', '.join(_ENGINES)}")
    engine = engine or ("llama" if _is_gguf_quant(quant) else "vllm")
    needed, weight_gb = size_vram(inspection, context, agents, quant, params_billions)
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
        "weights_gb": round(weight_gb, 2),
        "kv_cache_gb": round(kv_gb, 2),
        "vram_needed_gb": needed,
        "fits": best is not None,
        "offer": _offer_row(best) if best else None,
        "reason": "",
        "suggestions": [],
        "nearest_offer": None,
    }
    if best:
        return out

    cap = f"US${budget:g}/h" if budget is not None else "o teto"
    if fitting:  # exists, but over budget
        cheapest = min(fitting, key=lambda o: o["hourly_cost_usd"])
        out["nearest_offer"] = _offer_row(cheapest)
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
        room_gb = (
            biggest * _SIZING_DEFAULTS["util"] - _SIZING_DEFAULTS["overhead_gb"] - weight_gb
        )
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
    params_billions: Optional[float] = typer.Option(
        None, "--params-billions",
        help="Parameter count in billions, for repos without safetensors metadata (GGUF).",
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
        if engine_opt is not None and engine_opt not in _ENGINES:
            raise ConfigError(f"--engine must be one of: {', '.join(_ENGINES)}")
        needed, _ = size_vram(insp, context_length, agents, quant, params_billions)
        eng = context.engine()
        cfg = eng.config
        budget = budget_opt if budget_opt is not None else cfg.budget.max_hourly_cost_usd
        # Search by the agentic need, without the config's own VRAM floor or cost
        # cap, so a "no fit" can name the card that would fit if the cap rose.
        cfg.budget.max_hourly_cost_usd = None
        # Providers filter by vram_gb >= min_vram_gb, so a floor at `needed` hides
        # every card when none fits and the suggestions would have nothing to size
        # against. Fetch once without a floor (for suggestions), then with the
        # floor last, so the cached quote (`setup --offer`) holds the fitting cards.
        cfg.compute.gpu.min_vram_gb = 1
        wide = eng.offers(limit=1000)
        cfg.compute.gpu.min_vram_gb = int(needed)
        narrow = eng.offers(limit=200)
        rows = list({str(o["id"]): o for o in [*wide, *narrow]}.values())
        result = build_recommendation(
            insp, model=model, context=context_length, agents=agents, quant=quant,
            offers=rows, budget=float(budget) if budget is not None else None,
            engine=engine_opt, params_billions=params_billions,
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
