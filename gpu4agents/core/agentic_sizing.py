"""KV-cache and agentic VRAM math for sizing a GPU, from model dimensions.

Pure functions: no I/O, no network, stdlib only. Sizes are in decimal GB
(1e9 bytes), matching how cloud GPU VRAM is quoted.
"""

from __future__ import annotations


def _check_positive(context_length: int, max_seqs: int) -> None:
    if context_length < 1:
        raise ValueError(f"context_length must be >= 1, got {context_length}")
    if max_seqs < 1:
        raise ValueError(f"max_seqs must be >= 1, got {max_seqs}")


def kv_cache_gb(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    context_length: int,
    max_seqs: int,
    kv_bytes: float = 2.0,
) -> float:
    """KV-cache size for ``max_seqs`` sequences each holding ``context_length`` tokens.

    Keys and values are both stored, hence the leading 2. ``kv_bytes`` is the
    bytes per element: 2.0 for fp16 (default), 1.0 for an fp8 KV cache.
    """
    _check_positive(context_length, max_seqs)
    total_bytes = 2 * n_layers * n_kv_heads * head_dim * context_length * max_seqs * kv_bytes
    return total_bytes / 1e9


def agentic_vram_gb(
    weight_gb: float,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    context_length: int,
    max_seqs: int,
    kv_bytes: float = 2.0,
    overhead_gb: float = 2.0,
    util: float = 0.90,
) -> float:
    """Total GPU memory to provision: weights + KV cache + fixed overhead,
    divided by the fraction of VRAM the serving engine may use (``util``).
    """
    if not 0 < util <= 1:
        raise ValueError(f"util must be in (0, 1], got {util}")
    kv = kv_cache_gb(n_layers, n_kv_heads, head_dim, context_length, max_seqs, kv_bytes)
    return (weight_gb + kv + overhead_gb) / util
