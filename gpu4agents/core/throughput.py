"""Single-stream decode-throughput estimate for sizing a GPU by speed.

Autoregressive decode is memory-bound: generating one token reads every active
weight from VRAM once, so the ceiling is the card's memory bandwidth divided by
the bytes moved per token. For a mixture-of-experts model only the *active*
params move, which is why a 30B-A3B model decodes far faster than its total
suggests.

This is a heuristic, not an oracle - it ignores prefill, batching, KV-cache
reads and kernel quality, so treat it as an order-of-magnitude per-stream figure
and confirm with a real benchmark. Pure functions: stdlib only, no I/O.
"""

from __future__ import annotations

# Fraction of peak memory bandwidth a real decode loop reaches (MFU for the
# memory system). Measured decode usually lands around 0.7-0.85 of peak.
DEFAULT_DECODE_EFFICIENCY = 0.8


def estimate_decode_tok_s(
    active_params_b: float,
    bytes_per_param: float,
    bandwidth_gbps: float,
    efficiency: float = DEFAULT_DECODE_EFFICIENCY,
) -> float:
    """Tokens per second for one decode stream.

    ``active_params_b`` is active parameters in billions, ``bytes_per_param`` the
    weight size (2.0 fp16, 1.0 fp8, ~0.5 for 4-bit), ``bandwidth_gbps`` the card's
    memory bandwidth in GB/s. Bytes moved per token = active_params * bytes_per_param;
    tok/s = bandwidth * efficiency / that.
    """
    if active_params_b <= 0:
        raise ValueError(f"active_params_b must be > 0, got {active_params_b}")
    if bytes_per_param <= 0:
        raise ValueError(f"bytes_per_param must be > 0, got {bytes_per_param}")
    if bandwidth_gbps <= 0:
        raise ValueError(f"bandwidth_gbps must be > 0, got {bandwidth_gbps}")
    if not 0 < efficiency <= 1:
        raise ValueError(f"efficiency must be in (0, 1], got {efficiency}")
    bytes_per_token_gb = active_params_b * bytes_per_param  # billions * bytes = GB
    return bandwidth_gbps * efficiency / bytes_per_token_gb
