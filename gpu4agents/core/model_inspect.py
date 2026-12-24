"""Where gpu.yaml's model-specific values actually come from.

Two public, documented HuggingFace endpoints - not scraping, not guessing:

    https://huggingface.co/api/models/<repo>           (HF Hub API)
        -> safetensors.total / safetensors.parameters (real on-disk param
           count, broken down by dtype), tags, pipeline_tag, gated status

    https://huggingface.co/<repo>/raw/<revision>/config.json
        -> architectures, model_type, torch_dtype, quantization_config,
           max_position_embeddings, rope_scaling, auto_map (its presence is
           the actual signal HF's own `transformers`/vLLM use to decide
           whether a repo needs --trust-remote-code)

`gpu inspect-model <repo>` fetches both, derives a VRAM estimate and a
tool-call-parser guess from them, and prints a ready `gpu_runtime:` snippet -
every number it prints traces back to one of the two documents above, and the
command says which field.

This is deliberately a heuristic, not an oracle: total_params * bytes_per_param
is the weight footprint; KV cache and activation memory depend on context
length and concurrency this module has no way to know, so a flat overhead
margin stands in for them. Hybrid/linear-attention architectures (Gated-
DeltaNet, Mamba, ...) additionally need a modern-enough GPU regardless of how
much VRAM it has - flagged separately, not folded into the VRAM number.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx

from .agentic_sizing import agentic_vram_gb
from .errors import JambuError
from .paths import gpu_home
from .tool_parsers import guess_tool_call_parser

HF_API_BASE = "https://huggingface.co/api/models"
HF_HUB_BASE = "https://huggingface.co"

# HuggingFace rate-limits anonymous reads (HTTP 429); boot-time proxies and the
# hub itself also return transient 5xx. Retry those a few times with a short
# backoff, cache every good JSON document, and fall back to the cache when a
# fetch is rate-limited, so a `gpu recommend` does not fail on a shared IP.
_HF_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_HF_ATTEMPTS = 4
_HF_BACKOFF = 1.5


def _hf_cache_path(url: str) -> Path:
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:40]
    return gpu_home() / "cache" / "hf" / f"{key}.json"


def _hf_cache_read(url: str) -> Optional[dict[str, Any]]:
    try:
        return json.loads(_hf_cache_path(url).read_text())
    except (OSError, ValueError):
        return None


def _hf_cache_write(url: str, data: dict[str, Any]) -> None:
    path = _hf_cache_path(url)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    except OSError:
        pass  # the cache is best-effort; a read-only home must not break a fetch


def _hf_retry_after(response: httpx.Response, default: float) -> float:
    raw = response.headers.get("retry-after")
    if raw:
        try:
            return min(float(raw), 30.0)
        except ValueError:
            return default
    return default


def _hf_get(url: str, headers: dict[str, str], timeout: float) -> httpx.Response:
    """GET ``url``, retrying 429/5xx and transient network errors with backoff.

    Returns the final response (the caller interprets its status); raises
    ``ModelInspectError`` only when the network never answered.
    """
    response: Optional[httpx.Response] = None
    for attempt in range(_HF_ATTEMPTS):
        try:
            response = httpx.get(url, headers=headers, timeout=timeout)
        except httpx.HTTPError as exc:
            if attempt + 1 < _HF_ATTEMPTS:
                time.sleep(_HF_BACKOFF * (attempt + 1))
                continue
            raise ModelInspectError(f"could not reach huggingface.co: {exc}") from exc
        if response.status_code in _HF_RETRY_STATUSES and attempt + 1 < _HF_ATTEMPTS:
            time.sleep(_hf_retry_after(response, _HF_BACKOFF * (attempt + 1)))
            continue
        return response
    assert response is not None  # the loop runs at least once
    return response

# dtype/quant-method name -> bytes per parameter. Sources: the same strings
# HF's `safetensors` API and `config.json`'s `torch_dtype` /
# `quantization_config.quant_method` use.
_BYTES_PER_DTYPE: dict[str, float] = {
    "f64": 8.0, "float64": 8.0,
    "f32": 4.0, "float32": 4.0,
    "f16": 2.0, "float16": 2.0,
    "bf16": 2.0, "bfloat16": 2.0,
    "f8_e4m3": 1.0, "f8_e5m2": 1.0, "fp8": 1.0, "float8": 1.0,
    "i8": 1.0, "int8": 1.0,
    "i4": 0.5, "int4": 0.5,
    "awq": 0.5, "gptq": 0.5, "bitsandbytes_4bit": 0.5, "nf4": 0.5,
    "nvfp4": 0.5,
    # MXFP4: 4-bit values plus a shared 8-bit scale per 32-value block, with the
    # attention and embeddings left in bf16. openai/gpt-oss-120b ships 117B
    # parameters in ~65 GB of weights, about 0.55 bytes per parameter.
    "mxfp4": 0.55,
}

# model_type / architectures substrings known to use hybrid linear-attention
# (Gated-DeltaNet, Mamba, ...) - these need a modern GPU (Ampere or newer)
# for their Triton/FLA kernels regardless of how much VRAM it has. Confirmed
# the hard way: a Turing card (Quadro RTX 8000) failed to boot vLLM at all
# for a qwen3_5 model; an Ampere card (RTX A6000) worked immediately.
_HYBRID_ATTENTION_MARKERS = (
    "qwen3_5", "qwen3_6", "qwen3_8", "qwen3_next",
    "jamba", "zamba", "mamba", "bamba", "recurrent_gemma",
    "falcon_mamba", "deltanet", "gdn", "minimax",
)

# layer_types substrings that mark a layer as NOT holding a context-growing KV
# cache (a linear-attention / Mamba / recurrent layer with a fixed state).
_LINEAR_LAYER_MARKERS = (
    "linear", "mamba", "recurrent", "ssm", "conv", "delta", "gdn",
)


class ModelInspectError(JambuError):
    exit_code = 12


@dataclass
class ModelInspection:
    repo_id: str
    revision: str

    # Raw source documents, kept so callers/tests can cite exactly where a
    # number came from.
    hf_api: dict[str, Any] = field(default_factory=dict)
    hf_config: dict[str, Any] = field(default_factory=dict)

    total_params: Optional[int] = None
    param_dtype: Optional[str] = None
    quant_method: Optional[str] = None
    bytes_per_param: Optional[float] = None

    architectures: list[str] = field(default_factory=list)
    model_type: Optional[str] = None
    max_position_embeddings: Optional[int] = None
    needs_trust_remote_code: bool = False
    is_hybrid_attention: bool = False
    gated: bool = False

    suggested_tool_call_parser: Optional[str] = None

    notes: list[str] = field(default_factory=list)

    # Attention dimensions parsed from hf_config (None when absent); they feed
    # the KV-cache-aware sizing in agentic_min_vram_gb.
    n_hidden_layers: Optional[int] = None
    n_kv_heads: Optional[int] = None
    head_dim: Optional[int] = None

    # Mixture-of-experts routing, parsed from hf_config (None/0 when dense).
    # They feed the active-param estimate that drives throughput sizing.
    n_experts: Optional[int] = None
    n_experts_active: Optional[int] = None

    # For a hybrid (linear-attention/Mamba) model, how many layers bear a growing
    # KV cache. None when dense, or when hybrid but the pattern is unreadable.
    n_full_attn_layers: Optional[int] = None

    # True when the model ships multi-token-prediction (MTP) weights, so MTP
    # speculative decoding is an option (vLLM speculative_config method=mtp).
    supports_mtp: bool = False

    def __post_init__(self) -> None:
        cfg = self.hf_config or {}
        # Multimodal configs nest the language model under text_config.
        if "num_hidden_layers" not in cfg and isinstance(cfg.get("text_config"), dict):
            cfg = cfg["text_config"]
        heads = cfg.get("num_attention_heads")
        if self.n_hidden_layers is None:
            self.n_hidden_layers = cfg.get("num_hidden_layers")
        if self.n_kv_heads is None:
            self.n_kv_heads = cfg.get("num_key_value_heads") or heads
        if self.head_dim is None:
            hd = cfg.get("head_dim")
            hidden = cfg.get("hidden_size")
            if not hd and hidden and heads:
                hd = hidden // heads
            self.head_dim = hd or None
        # MoE: total expert count and how many fire per token. Key names differ
        # by family (Mixtral num_local_experts, Qwen num_experts, DeepSeek
        # n_routed_experts); experts-per-token is num_experts_per_tok everywhere.
        if self.n_experts is None:
            self.n_experts = (
                cfg.get("num_experts")
                or cfg.get("num_local_experts")
                or cfg.get("n_routed_experts")
            )
        if self.n_experts_active is None:
            self.n_experts_active = cfg.get("num_experts_per_tok")
        # Hybrid KV-bearing layer count: in a Mamba/linear-attention hybrid only
        # the attention layers hold a KV cache that grows with context; the
        # linear/Mamba layers keep a fixed state. Gated on is_hybrid_attention so
        # a dense sliding-window model (e.g. Gemma3, whose layer_types also lists
        # "full_attention") is NOT reduced - its sliding layers still bear a KV
        # cache, and dropping them would under-size the card. Count any layer
        # that is not linear/Mamba as KV-bearing, so a windowed layer still
        # counts (conservative). Prefer the explicit list, then the interval.
        if self.n_full_attn_layers is None and self.is_hybrid_attention:
            layer_types = cfg.get("layer_types")
            if isinstance(layer_types, list) and layer_types:
                kv_bearing = sum(
                    1 for t in layer_types
                    if not any(m in str(t).lower() for m in _LINEAR_LAYER_MARKERS))
                if 0 < kv_bearing < len(layer_types):
                    self.n_full_attn_layers = kv_bearing
            if self.n_full_attn_layers is None:
                interval = cfg.get("full_attention_interval")
                if isinstance(interval, int) and interval > 0 and self.n_hidden_layers:
                    self.n_full_attn_layers = max(1, math.ceil(self.n_hidden_layers / interval))
        if not self.supports_mtp:
            mtp_layers = cfg.get("mtp_num_hidden_layers")
            self.supports_mtp = bool(isinstance(mtp_layers, int) and mtp_layers > 0)

    # -- derived sizing -------------------------------------------------

    @property
    def weight_gb(self) -> Optional[float]:
        if self.total_params is None or self.bytes_per_param is None:
            return None
        return self.total_params * self.bytes_per_param / 1e9

    @property
    def is_moe(self) -> bool:
        return bool(self.n_experts and self.n_experts >= 2 and self.n_experts_active)

    @property
    def kv_layers(self) -> Optional[int]:
        """Layers that bear a growing KV cache: the full-attention count for a
        hybrid whose pattern we could read, else every layer."""
        return self.n_full_attn_layers or self.n_hidden_layers

    @property
    def active_fraction(self) -> float:
        """Share of parameters that move per token: 1.0 for a dense model, less
        for a MoE.

        For a MoE the exact active count needs per-expert dimensions the config
        rarely spells out, so this is a deliberately conservative estimate:
        a fixed always-on share (attention, embeddings, shared layers) plus the
        routed share k/E of the rest. It sits above the bare k/E ratio, so a
        throughput estimate built on it errs slow, not fast; on a model with
        many experts it can understate speed by up to ~3x. Pass an exact active
        count to the sizing instead when you have one.
        """
        if not self.is_moe:
            return 1.0
        always_on = 0.10
        return always_on + (1 - always_on) * (self.n_experts_active / self.n_experts)

    @property
    def active_params(self) -> Optional[int]:
        """Parameters that move per token: the inspected total times
        ``active_fraction`` (all of them for a dense model)."""
        if self.total_params is None:
            return None
        return round(self.total_params * self.active_fraction)

    @property
    def suggested_min_vram_gb(self) -> Optional[int]:
        """Weights + a flat headroom margin for KV cache/activations/runtime.

        Not exact - context length and concurrency change real KV-cache use
        and this function knows neither. Treat this as a floor to search
        offers from, not a guarantee; confirm with a real health check.
        """
        weight_gb = self.weight_gb
        if weight_gb is None:
            return None
        return math.ceil(weight_gb * 1.3 + 2.0)

    def agentic_min_vram_gb(
        self,
        context_length: int,
        max_seqs: int,
        weight_gb_override: Optional[float] = None,
    ) -> Optional[int]:
        """Weights + KV cache for the given context and concurrency.

        None when the config lacks the dimensions or the weight size is
        unknown. Unlike suggested_min_vram_gb, this scales with context.
        """
        weight_gb = weight_gb_override or self.weight_gb
        layers = self.kv_layers
        if not (weight_gb and layers and self.n_kv_heads and self.head_dim):
            return None
        return math.ceil(agentic_vram_gb(
            weight_gb, layers, self.n_kv_heads, self.head_dim,
            context_length, max_seqs,
        ))

    @property
    def suggested_context_length(self) -> int:
        cap = 32768
        if self.max_position_embeddings and self.max_position_embeddings < cap:
            return self.max_position_embeddings
        return cap

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "revision": self.revision,
            "total_params": self.total_params,
            "param_dtype": self.param_dtype,
            "quant_method": self.quant_method,
            "bytes_per_param": self.bytes_per_param,
            "weight_gb": self.weight_gb,
            "suggested_min_vram_gb": self.suggested_min_vram_gb,
            "n_hidden_layers": self.n_hidden_layers,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "is_moe": self.is_moe,
            "n_experts": self.n_experts,
            "n_experts_active": self.n_experts_active,
            "active_params": self.active_params,
            "n_full_attn_layers": self.n_full_attn_layers,
            "kv_layers": self.kv_layers,
            "supports_mtp": self.supports_mtp,
            "architectures": self.architectures,
            "model_type": self.model_type,
            "max_position_embeddings": self.max_position_embeddings,
            "suggested_context_length": self.suggested_context_length,
            "needs_trust_remote_code": self.needs_trust_remote_code,
            "is_hybrid_attention": self.is_hybrid_attention,
            "gated": self.gated,
            "suggested_tool_call_parser": self.suggested_tool_call_parser,
            "notes": self.notes,
        }

    def to_profile_fragment(self) -> dict[str, Any]:
        """The catalog-entry shape for ``gpu.models.yaml`` - just the
        model-specific fields, no lifecycle/health/budget/watchdog (those are
        project policy, not model identity, and stay in each project's own
        gpu.yaml).
        """
        model: dict[str, Any] = {"id": self.repo_id}
        if self.gated:
            model["hf_token_env"] = "HF_TOKEN"
        if self.needs_trust_remote_code:
            model["trust_remote_code"] = True

        gpu: dict[str, Any] = {"count": 1}
        if self.suggested_min_vram_gb:
            gpu["min_vram_gb"] = self.suggested_min_vram_gb
        if self.is_hybrid_attention and self.suggested_min_vram_gb and self.suggested_min_vram_gb <= 44:
            gpu["name_filter"] = "A6000"

        runtime: dict[str, Any] = {
            "engine": "vllm",
            "context_length": self.suggested_context_length,
            # auto either way: resolves the parser automatically when
            # recognized, stays off (never fights a model that doesn't do
            # tool calling) when it isn't - see docs/CHOOSING_A_MODEL.md.
            "tool_calling": "auto",
        }
        if self.quant_method:
            runtime["dtype"] = "auto"

        return {"model": model, "compute": {"gpu": gpu}, "runtime": runtime}

    def to_yaml_snippet(self) -> str:
        lines = ["gpu_runtime:", "  model:", f"    id: {self.repo_id}"]
        if self.gated:
            lines.append("    hf_token_env: HF_TOKEN  # gated repo - needs a real HF token")
        if self.needs_trust_remote_code:
            lines.append("    trust_remote_code: true  # config.json has auto_map (custom code)")
        lines.append("")
        lines.append("  compute:")
        lines.append("    gpu:")
        vram = self.suggested_min_vram_gb
        if vram:
            lines.append(f"      min_vram_gb: {vram}  # estimate, see notes")
        else:
            lines.append("      min_vram_gb: 24  # UNKNOWN - safetensors metadata unavailable, size manually")
        if self.is_hybrid_attention:
            # A6000 (48GB, Ampere) is only a safe default when the estimate
            # actually fits it - naming a card too small for a 70GB+ model
            # would just make every offer search come back empty.
            if vram and vram <= 44:
                lines.append(
                    "      name_filter: A6000  # hybrid linear-attention: needs Ampere+, not Turing"
                )
            else:
                lines.append(
                    "      # hybrid linear-attention needs Ampere+ (not Turing), but this "
                    "model is too big for a single 48GB card - either search a bigger one "
                    "(A100/H100 80GB) or split across multiple Ampere+ GPUs, e.g.:"
                )
                lines.append("      # count: 2  # + runtime.tensor_parallel_size: 2")
        lines.append("      count: 1")
        lines.append("")
        lines.append("  runtime:")
        lines.append("    engine: vllm")
        lines.append(f"    context_length: {self.suggested_context_length}")
        if self.quant_method:
            lines.append("    dtype: auto  # quantization declared in the checkpoint's own config.json")
        if self.suggested_tool_call_parser:
            lines.append(
                f"    tool_calling: auto  # resolves to {self.suggested_tool_call_parser} automatically"
            )
        else:
            lines.append("    tool_calling: auto  # gpu couldn't guess a parser for this repo name")
            lines.append("    # tool_call_parser: ???  # set explicitly if this model does tool calling")
        return "\n".join(lines) + "\n"


def _extract_dtype_and_params(api_data: dict[str, Any]) -> tuple[Optional[int], Optional[str]]:
    """From the HF Hub API's `safetensors` field - the real, on-disk shape."""
    safetensors = api_data.get("safetensors") or {}
    total = safetensors.get("total")
    per_dtype = safetensors.get("parameters") or {}
    if not per_dtype:
        return total, None
    dominant = max(per_dtype.items(), key=lambda kv: kv[1])[0]
    return total, dominant


def _bytes_per_param_for(dtype: Optional[str], quant_method: Optional[str]) -> Optional[float]:
    for candidate in (quant_method, dtype):
        if not candidate:
            continue
        key = str(candidate).lower().replace("-", "_")
        if key in _BYTES_PER_DTYPE:
            return _BYTES_PER_DTYPE[key]
    return None


def _is_hybrid_attention(model_type: Optional[str], architectures: list[str]) -> bool:
    haystack = " ".join([model_type or "", *architectures]).lower()
    return any(marker in haystack for marker in _HYBRID_ATTENTION_MARKERS)


def _hf_denied_message(repo_id: str, status: int, token: Optional[str]) -> str:
    """A 401/403 means two very different things. With a token, the token is the
    problem (invalid, expired, or without access) — saying "gated" sent users
    hunting for a model problem that isn't there (a stale smoke-test token once
    read as a private repo and failed `gpu setup` with exit 2). Without a token,
    it is the model that needs one."""
    if token:
        return (
            f"HuggingFace denied '{repo_id}' (HTTP {status}) with the token set: the HF token is "
            "invalid, expired, or lacks access. Fix HF_TOKEN, or drop it if the repo is public."
        )
    return f"'{repo_id}' is gated or private - set HF_TOKEN (a real token with access) and retry"


def fetch_hf_api_metadata(
    repo_id: str, token: Optional[str] = None, timeout: float = 20.0
) -> dict[str, Any]:
    """GET https://huggingface.co/api/models/<repo_id>"""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = f"{HF_API_BASE}/{repo_id}"
    response = _hf_get(url, headers, timeout)
    if response.status_code == 404:
        raise ModelInspectError(f"'{repo_id}' was not found on HuggingFace")
    if response.status_code in (401, 403):
        raise ModelInspectError(_hf_denied_message(repo_id, response.status_code, token))
    if response.status_code == 429:
        cached = _hf_cache_read(url)
        if cached is not None:
            return cached
        raise ModelInspectError(
            f"HuggingFace rate-limited the metadata fetch for '{repo_id}' (429); "
            "set HF_TOKEN (a real token) or retry shortly"
        )
    if response.status_code >= 400:
        raise ModelInspectError(f"HuggingFace API returned {response.status_code} for '{repo_id}'")
    data = response.json()
    _hf_cache_write(url, data)
    return data


def fetch_hf_config(
    repo_id: str, revision: str = "main", token: Optional[str] = None, timeout: float = 20.0
) -> dict[str, Any]:
    """GET https://huggingface.co/<repo_id>/raw/<revision>/config.json"""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = f"{HF_HUB_BASE}/{repo_id}/raw/{revision}/config.json"
    response = _hf_get(url, headers, timeout)
    if response.status_code == 404:
        # Not every repo ships a config.json at the root (some are pure GGUF
        # repos, for instance) - this is not fatal, just less precise.
        return {}
    if response.status_code in (401, 403):
        raise ModelInspectError(_hf_denied_message(repo_id, response.status_code, token))
    if response.status_code == 429:
        cached = _hf_cache_read(url)
        if cached is not None:
            return cached
        raise ModelInspectError(
            f"HuggingFace rate-limited the config.json fetch for '{repo_id}' (429); "
            "set HF_TOKEN or retry shortly"
        )
    if response.status_code >= 400:
        raise ModelInspectError(f"HuggingFace returned {response.status_code} fetching config.json")
    try:
        data = response.json()
    except ValueError:
        return {}
    _hf_cache_write(url, data)
    return data


def inspect_model(
    repo_id: str, revision: str = "main", token: Optional[str] = None
) -> ModelInspection:
    api_data = fetch_hf_api_metadata(repo_id, token=token)
    config = fetch_hf_config(repo_id, revision=revision, token=token)

    total_params, dtype_from_weights = _extract_dtype_and_params(api_data)
    quant_method = None
    quant_config = config.get("quantization_config")
    if isinstance(quant_config, dict):
        quant_method = quant_config.get("quant_method")

    dtype = dtype_from_weights or config.get("torch_dtype")
    bytes_per_param = _bytes_per_param_for(dtype, quant_method)

    architectures = list(config.get("architectures") or [])
    model_type = config.get("model_type")

    result = ModelInspection(
        repo_id=repo_id,
        revision=revision,
        hf_api=api_data,
        hf_config=config,
        total_params=total_params,
        param_dtype=dtype,
        quant_method=quant_method,
        bytes_per_param=bytes_per_param,
        architectures=architectures,
        model_type=model_type,
        max_position_embeddings=config.get("max_position_embeddings"),
        needs_trust_remote_code="auto_map" in config,
        is_hybrid_attention=_is_hybrid_attention(model_type, architectures),
        gated=bool(api_data.get("gated")),
        suggested_tool_call_parser=guess_tool_call_parser(repo_id),
    )

    if total_params is None:
        result.notes.append(
            "no safetensors metadata from the HF API - this repo may be GGUF-only "
            "or not indexed; size compute.gpu.min_vram_gb manually"
        )
    if bytes_per_param is None and total_params is not None:
        result.notes.append(
            f"could not map dtype '{dtype}' to a byte width - "
            "suggested_min_vram_gb is unavailable, size manually"
        )
    if result.is_hybrid_attention:
        result.notes.append(
            "hybrid linear-attention architecture (Gated-DeltaNet/Mamba-style) - "
            "needs an Ampere-or-newer GPU for its Triton/FLA kernels; a Turing card "
            "(e.g. Quadro RTX 8000) will fail to boot regardless of VRAM"
        )
    if result.needs_trust_remote_code:
        result.notes.append("config.json has auto_map - set model.trust_remote_code: true")
    if not result.suggested_tool_call_parser:
        result.notes.append(
            "gpu could not guess a --tool-call-parser from this repo name "
            "(common for fine-tunes with custom names) - if the base model does "
            "tool calling, set runtime.tool_call_parser explicitly and verify with "
            "a live request; if unsure, leave tool_calling: auto (off) and test later"
        )
    if (
        result.max_position_embeddings
        and result.max_position_embeddings > result.suggested_context_length
    ):
        result.notes.append(
            f"native context is {result.max_position_embeddings} tokens - "
            f"suggesting {result.suggested_context_length} as a cheaper default; "
            "raise runtime.context_length deliberately if you need more"
        )

    return result


# Image models whose peak memory (the VAE decode at full resolution, the text
# encoders loaded beside the denoiser) is far above what their weights suggest.
# (substring of the lowercased repo id) -> (min GB, GB to be safe at high resolution)
KNOWN_VRAM_FLOORS = (
    ("stable-diffusion-xl", (16, 24)),
    ("sdxl", (16, 24)),
    ("flux", (24, 32)),
    ("stable-diffusion-3", (24, 32)),
)


def known_vram_floor(model_id: str) -> Optional[tuple[int, int]]:
    """(minimum, safe) VRAM in GB for a model whose peak the weights hide, else None."""
    lowered = (model_id or "").lower()
    for needle, floor in KNOWN_VRAM_FLOORS:
        if needle in lowered:
            return floor
    return None


def hybrid_seqs_warning(
    is_hybrid: bool, max_num_seqs: Optional[int], context_length: Optional[int]
) -> Optional[str]:
    """Why a hybrid model with no max_num_seqs can OOM on boot, or None.

    A hybrid (Mamba / linear-attention) model keeps a fixed per-sequence state
    in its linear layers, sized for max_num_seqs sequences. vLLM's default
    max_num_seqs is large (1024+); on a long context that state alone can
    exceed VRAM and the server dies at startup — after the machine is already
    rented. Only the unambiguous case (a hybrid with max_num_seqs unset) is
    flagged; we do not guess a "too high" threshold we cannot size precisely.
    """
    if not is_hybrid or max_num_seqs is not None:
        return None
    ctx = f" at context {context_length}" if context_length else ""
    return (
        "this is a hybrid (Mamba/linear-attention) model and runtime.max_num_seqs is "
        f"unset: vLLM's large default can overrun the fixed per-sequence Mamba state{ctx} "
        "and the server may OOM on boot, after the machine is rented. Set max_num_seqs to "
        "your real concurrency first (e.g. `gpu recommend --model <id> --agents N --write`)."
    )
