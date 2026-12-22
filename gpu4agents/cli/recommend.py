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
from ..core.throughput import estimate_decode_tok_s
from ..providers.gpus import compute_cap, memory_bandwidth_gbps

# Native FP8 tensor cores: Ada (8.9), Hopper (9.0), Blackwell. Below this a card
# can run FP8 weights but without the memory-bandwidth win the estimate assumes.
_FP8_MIN_COMPUTE_CAP = 8.9
# FP8 weights are one byte per parameter.
_FP8_BYTES_PER_PARAM = 1.0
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


def _total_params(inspection, params_billions: Optional[float]) -> Optional[int]:
    """Parameter count to size from: --params-billions, else the inspected
    total, else the GGUF total from the HF API. The one source both the VRAM
    and the throughput math read, so they never disagree."""
    if params_billions:
        return int(params_billions * 1e9)
    if getattr(inspection, "total_params", None):
        return inspection.total_params
    gguf = ((getattr(inspection, "hf_api", None) or {}).get("gguf") or {}).get("total")
    return int(gguf) if gguf else None


def size_vram(
    inspection, context: int, agents: int, quant: Optional[str],
    params_billions: Optional[float] = None,
) -> tuple[int, float]:
    """(vram_needed_gb, weight_gb). Raises ConfigError when it cannot be sized."""
    total = _total_params(inspection, params_billions)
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


def _offer_row(o: dict[str, Any], est_tok_s: Optional[int] = None) -> dict[str, Any]:
    return {
        "id": o["id"], "gpu": o["gpu"], "vram_gb": o["vram_gb"],
        "hourly_cost_usd": o["hourly_cost_usd"], "region": o.get("region"),
        "est_tok_s": est_tok_s,
    }


def _tok_s_estimator(active_params_b: Optional[float], bytes_per_param: Optional[float]):
    """A function offer -> estimated single-stream decode tok/s (int), or None
    when the model's active size, its dtype, or the card's bandwidth is unknown.
    """
    def estimate(offer: dict[str, Any]) -> Optional[int]:
        if not active_params_b or not bytes_per_param:
            return None
        bw = memory_bandwidth_gbps(offer.get("gpu") or "")
        if not bw:
            return None
        return round(estimate_decode_tok_s(active_params_b, bytes_per_param, bw))
    return estimate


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
    min_throughput: Optional[float] = None,
    active_params_billions: Optional[float] = None,
) -> dict[str, Any]:
    """Size the VRAM and choose the cheapest fitting offer within ``budget``.

    When ``min_throughput`` is set, a card must also clear that estimated
    single-stream tok/s, so a cheap card that fits but decodes too slowly is
    skipped. Throughput is estimated from the card's memory bandwidth and the
    model's *active* params (``active_params_billions`` overrides the inspected
    estimate, which matters for a mixture-of-experts model).
    """
    if engine is not None and engine not in _ENGINES:
        raise ConfigError(f"--engine must be one of: {', '.join(_ENGINES)}")
    if min_throughput is not None and min_throughput <= 0:
        raise ConfigError("--min-throughput must be > 0")
    if active_params_billions is not None and active_params_billions <= 0:
        raise ConfigError("--active-params-billions must be > 0")
    engine = engine or ("llama" if _is_gguf_quant(quant) else "vllm")
    needed, weight_gb = size_vram(inspection, context, agents, quant, params_billions)
    # For a hybrid (Mamba/linear-attention) model only the full-attention layers
    # bear a growing KV cache; kv_layers is that count, or every layer otherwise.
    kv_layers = getattr(inspection, "kv_layers", None) or inspection.n_hidden_layers
    is_hybrid = bool(getattr(inspection, "n_full_attn_layers", None))
    kv_gb = kv_cache_gb(
        kv_layers, inspection.n_kv_heads, inspection.head_dim,
        context, agents,
    )

    # Active params (billions) and served dtype drive the throughput estimate.
    # The total comes from the same source as the VRAM math (so --params-billions
    # feeds both), scaled by the MoE active fraction; an explicit count wins.
    if active_params_billions:
        active_b: Optional[float] = active_params_billions
    else:
        total = _total_params(inspection, params_billions)
        frac = getattr(inspection, "active_fraction", 1.0)
        active_b = total * frac / 1e9 if total else None
    bpp = quant_bytes_per_param(quant) or getattr(inspection, "bytes_per_param", None)
    estimate = _tok_s_estimator(active_b, bpp)

    # A floor is meaningless if no card can be estimated at all: refuse rather
    # than silently ignore it.
    if min_throughput is not None and (active_b is None or bpp is None):
        raise ConfigError(
            f"--min-throughput needs a throughput estimate, but '{getattr(inspection, 'repo_id', model)}' "
            "has no active-param count or no known dtype. Pass --active-params-billions "
            "(and --quant for a GGUF) so tok/s can be estimated."
        )

    fitting = [o for o in offers if o["vram_gb"] >= needed]
    # With a floor, a card must have a KNOWN estimate that clears it. A card
    # whose bandwidth is unknown is not treated as passing: that would hand back
    # a card that may be far too slow.
    if min_throughput is None:
        fast_enough = list(fitting)
    else:
        fast_enough = [
            o for o in fitting
            if (est := estimate(o)) is not None and est >= min_throughput
        ]
    affordable = [o for o in fast_enough if budget is None or o["hourly_cost_usd"] <= budget]
    best = min(affordable, key=lambda o: o["hourly_cost_usd"]) if affordable else None

    out: dict[str, Any] = {
        "model": model, "engine": engine, "quant": quant,
        "context": context, "agents": agents,
        "weights_gb": round(weight_gb, 2),
        "kv_cache_gb": round(kv_gb, 2),
        "vram_needed_gb": needed,
        "active_params_b": round(active_b, 2) if active_b else None,
        "min_throughput": min_throughput,
        "est_tok_s": estimate(best) if best else None,
        "est_tok_s_basis": "single_stream",
        "kv_layers": kv_layers,
        # A hybrid's Mamba cache is sized for max_num_seqs; vLLM's 1024 default
        # overruns it at long context, so size it to the concurrency asked for.
        "recommended_max_num_seqs": agents if is_hybrid else None,
        "speedup_path": None,
        "fits": best is not None,
        "offer": _offer_row(best, estimate(best)) if best else None,
        "reason": "",
        "suggestions": [],
        "nearest_offer": None,
    }
    if best:
        return out

    cap = f"US${budget:g}/h" if budget is not None else "o teto"
    # Three ways to miss, each with a next step the user can act on:
    if not fitting:
        out["reason"] = (
            f"nenhuma oferta {'<= ' + cap + ' ' if budget is not None else ''}atende {needed} GB"
        )
        out["suggestions"] = _suggestions(
            inspection, weight_gb, context, agents, offers, budget, fitting)
    elif min_throughput is not None and not fast_enough:
        # Fits, but nothing (at any price) clears the speed floor at the default
        # dtype. Before giving up, see whether serving FP8 (+ MTP) would clear it.
        path = None
        if quant is None:
            path = _fp8_speedup_path(
                inspection, fitting, budget, min_throughput, active_b, agents,
                out["recommended_max_num_seqs"])
        fastest = max(fitting, key=lambda o: (estimate(o) or -1))
        fastest_tok = estimate(fastest)
        out["nearest_offer"] = _offer_row(fastest, fastest_tok)
        tok_txt = f"{fastest_tok} tok/s" if fastest_tok is not None else "tok/s desconhecido"
        if path is not None:
            out["speedup_path"] = path
            extras = "FP8+MTP" if path["mtp"] else "FP8"
            o = path["offer"]
            out["reason"] = (
                f"o dtype padrao nao chega a {min_throughput:g} tok/s (melhor ~{fastest_tok}), "
                f"mas {extras} chega: ~{path['est_tok_s']} tok/s em {o['gpu']} a "
                f"US${o['hourly_cost_usd']:g}/h (oferta {o['id']})"
            )
            args = " ".join(f"{k}={v}" for k, v in path["vllm_args"].items())
            out["suggestions"] = [
                f"servir {extras} nessa placa para chegar a >= {min_throughput:g} tok/s",
                f"vllm_args: {args}",
            ]
        else:
            out["reason"] = (
                f"nenhuma oferta estima >= {min_throughput:g} tok/s; a mais rapida que atende "
                f"{needed} GB e {fastest['gpu']} a US${fastest['hourly_cost_usd']:g}/h ({tok_txt}, "
                f"oferta {fastest['id']})"
            )
            out["suggestions"] = _throughput_suggestions(quant, fastest_tok)
    else:
        # Fast enough exists (or no floor), but every such card is over budget.
        cheapest = min(fast_enough, key=lambda o: o["hourly_cost_usd"])
        out["nearest_offer"] = _offer_row(cheapest, estimate(cheapest))
        floor_txt = f" a >= {min_throughput:g} tok/s" if min_throughput is not None else ""
        out["reason"] = (
            f"nenhuma oferta <= {cap} atende {needed} GB{floor_txt}; a mais barata que "
            f"atende e {cheapest['gpu']} a US${cheapest['hourly_cost_usd']:g}/h "
            f"(oferta {cheapest['id']})"
        )
        out["suggestions"] = _suggestions(
            inspection, weight_gb, context, agents, fast_enough, budget, fast_enough)
    return out


def _throughput_suggestions(quant: Optional[str], fastest_tok: Optional[int]) -> list[str]:
    """Advice for a speed miss - reducing context or agents cannot raise
    single-stream decode, so those VRAM suggestions are left out."""
    out: list[str] = []
    if fastest_tok is not None:
        out.append(f"baixar --min-throughput para <= {fastest_tok} tok/s (a oferta mais rapida que cabe)")
    if not _is_gguf_quant(quant):
        out.append("servir em FP8/FP4 (--quant) para mover menos bytes por token e acelerar o decode")
    out.append("escolher um modelo menor ou, num MoE, um com menos parametros ativos")
    out.append("alugar uma placa mais rapida (maior largura de banda de memoria), se houver teto")
    return out


def _fp8_speedup_path(
    inspection, fitting: list[dict[str, Any]], budget: Optional[float],
    min_throughput: float, active_b: Optional[float], agents: int,
    recommended_max_num_seqs: Optional[int],
) -> Optional[dict[str, Any]]:
    """When the default dtype misses the floor, the cheapest fitting+affordable
    FP8-capable card whose FP8 estimate clears it, with the vLLM args to get
    there (FP8, plus MTP speculative decoding when the model ships MTP weights).

    FP8 weights are half the bytes of bf16, so the memory-bound decode estimate
    roughly doubles. None when no such card exists. Uses the bf16-fitting set:
    FP8 only shrinks VRAM, so those cards still fit.
    """
    if not active_b:
        return None
    fp8_estimate = _tok_s_estimator(active_b, _FP8_BYTES_PER_PARAM)
    candidates: list[tuple[dict[str, Any], int]] = []
    for o in fitting:
        if budget is not None and o["hourly_cost_usd"] > budget:
            continue
        cc = compute_cap(o.get("gpu") or "")
        # Require a KNOWN compute capability >= 8.9: an unknown card might be a
        # Turing (no FP8 at all), so claiming the FP8 speedup on it would be a
        # promise we cannot keep. Unknown is excluded, the safe direction.
        if cc is None or cc < _FP8_MIN_COMPUTE_CAP:
            continue
        est = fp8_estimate(o)
        if est is not None and est >= min_throughput:
            candidates.append((o, est))
    if not candidates:
        return None
    offer, est = min(candidates, key=lambda c: c[0]["hourly_cost_usd"])
    mtp = bool(getattr(inspection, "supports_mtp", False))
    vllm_args: dict[str, Any] = {"quantization": "fp8"}
    # max_num_seqs only matters (and only protects the Mamba cache) for a hybrid.
    if recommended_max_num_seqs:
        vllm_args["max_num_seqs"] = recommended_max_num_seqs
    if mtp:
        vllm_args["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 2}
    return {
        "quant": "fp8", "mtp": mtp,
        "offer": _offer_row(offer, est), "est_tok_s": est, "vllm_args": vllm_args,
    }


def _suggestions(inspection, weight_gb, context, agents, offers, budget, fitting) -> list[str]:
    pool = [o for o in offers if budget is None or o["hourly_cost_usd"] <= budget] or offers
    out: list[str] = []
    if pool and weight_gb:
        biggest = max(o["vram_gb"] for o in pool)
        room_gb = (
            biggest * _SIZING_DEFAULTS["util"] - _SIZING_DEFAULTS["overhead_gb"] - weight_gb
        )
        kv_layers = getattr(inspection, "kv_layers", None) or inspection.n_hidden_layers
        per_token_gb = kv_cache_gb(
            kv_layers, inspection.n_kv_heads, inspection.head_dim, 1, 1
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


def build_runtime_overrides(result: dict, inspection, context_length: int) -> dict:
    """Turn a recommendation into the gpu.yaml runtime keys that serve it.

    Always sets the context length. Adds ``max_num_seqs`` when the model is a
    hybrid (its Mamba cache needs the cap). Adds MTP speculative decoding
    whenever the model ships MTP weights — a strict win, so it is automatic.
    Adds FP8 only when the recommendation needed it to clear the throughput
    floor (``speedup_path``); FP8 changes quality, so it is never added on its
    own. ``vllm_args`` is returned as a nested mapping for a deep merge.
    """
    overrides: dict = {"context_length": context_length}
    if result.get("recommended_max_num_seqs"):
        overrides["max_num_seqs"] = result["recommended_max_num_seqs"]
    vllm_args: dict = {}
    path = result.get("speedup_path") or {}
    if (path.get("vllm_args") or {}).get("quantization"):
        vllm_args["quantization"] = path["vllm_args"]["quantization"]
    if getattr(inspection, "supports_mtp", False):
        vllm_args["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 2}
    if vllm_args:
        overrides["vllm_args"] = vllm_args
    return overrides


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
    min_throughput: Optional[float] = typer.Option(
        None, "--min-throughput",
        help="Skip cards whose estimated single-stream decode is below this tok/s "
             "(60 is a usable floor for an interactive agent).",
    ),
    active_params_billions: Optional[float] = typer.Option(
        None, "--active-params-billions",
        help="Active params in billions, for a MoE (e.g. 3 for a 30B-A3B). Uses your "
             "exact active-param count instead of the estimate (tok/s stays a "
             "memory-bound ceiling).",
    ),
    write: bool = typer.Option(
        False, "--write",
        help="Apply the recommendation to gpu.yaml's runtime section (context, "
             "max_num_seqs, MTP when the model ships it, FP8 when it's needed to "
             "clear the floor). A .bak backup is kept; review before you rent.",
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
            min_throughput=min_throughput, active_params_billions=active_params_billions,
        )
    except JambuError as exc:
        handle(exc)
        return

    if write:
        from ..core.config import find_config, merge_runtime_overrides
        overrides = build_runtime_overrides(result, insp, context_length)
        cfg_path = find_config(Path.cwd())
        if cfg_path is None:
            handle(ConfigError("no gpu.yaml found to write to; run `gpu init` first"))
            return
        # The recommendation only holds for the context it sized, so --write sets
        # context_length to --context. Say so when that overwrites a different
        # value the file already had, so a deliberate setting is not lost quietly.
        prior_ctx = cfg.runtime.context_length
        try:
            merged = merge_runtime_overrides(cfg_path, overrides)
        except JambuError as exc:
            handle(exc)
            return
        result["written"] = {"path": str(cfg_path), "runtime": merged}
        if prior_ctx is not None and prior_ctx != context_length:
            result["written"]["context_changed_from"] = prior_ctx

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
    if getattr(insp, "n_full_attn_layers", None):
        console.print(
            f"  hybrid: KV counts {result['kv_layers']}/{insp.n_hidden_layers} "
            f"full-attention layers; the linear/Mamba layers' fixed per-sequence "
            f"state is NOT in this estimate, so keep headroom. Set max_num_seqs to "
            f"at least {result['recommended_max_num_seqs']} (your concurrency) and "
            f"no higher than needed - vLLM's 1024 default overruns the Mamba cache "
            f"at long context; confirm the cache fits with a real boot."
        )
    if result["active_params_b"]:
        moe = getattr(insp, "is_moe", False)
        console.print(
            f"  ~{result['active_params_b']:g}B active params"
            + (" (MoE estimate, rough, can understate speed up to ~3x - pass "
               "--active-params-billions for your exact count)"
               if moe and not active_params_billions else "")
        )
    if result["fits"]:
        o = result["offer"]
        tok = f", ~{o['est_tok_s']} tok/s" if o.get("est_tok_s") else ""
        console.print(Text(
            f"  fits: {o['gpu']} {o['vram_gb']:g} GB at ${o['hourly_cost_usd']:g}/h{tok} "
            f"(offer {o['id']}, {o['region'] or '-'})", style="green"))
        if o.get("est_tok_s"):
            caveat = (f"; with {agents} concurrent agents each stream gets less"
                      if agents > 1 else "")
            console.print(
                f"    ~{o['est_tok_s']} tok/s is a single-stream, memory-bound estimate"
                f"{caveat}; benchmark to confirm")
    elif result["speedup_path"]:
        # Not a fit at the default dtype, but FP8 (+ MTP) clears the floor.
        path = result["speedup_path"]
        o = path["offer"]
        extras = "FP8+MTP" if path["mtp"] else "FP8"
        console.print(Text(
            f"  reachable with {extras}: {o['gpu']} {o['vram_gb']:g} GB at "
            f"${o['hourly_cost_usd']:g}/h, ~{path['est_tok_s']} tok/s "
            f"(offer {o['id']}, {o['region'] or '-'})", style="yellow"))
        args = " ".join(f"{k}={v}" for k, v in path["vllm_args"].items())
        console.print(f"    serve with (starting point): {args}")
        console.print(
            "    (the default-dtype offer does not clear the floor; ~tok/s is a "
            "memory-bound estimate and MTP acceptance varies - benchmark to confirm)")
    else:
        console.print(Text(f"  no fit: {result['reason']}", style="red"))
        for s in result["suggestions"]:
            console.print(f"    - {s}")

    if write and result.get("written"):
        w = result["written"]
        applied = ", ".join(f"{k}={v}" for k, v in w["runtime"].items()
                            if k in ("context_length", "max_num_seqs", "vllm_args"))
        console.print(Text(
            f"  wrote runtime to {w['path']} ({applied}); backup at {w['path']}.bak - "
            "review before you rent", style="cyan"))
        if "context_changed_from" in w:
            console.print(Text(
                f"  note: context_length was {w['context_changed_from']}, now "
                f"{context_length} (pass --context to keep a different value)",
                style="yellow"))
