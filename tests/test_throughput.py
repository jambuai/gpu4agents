"""Single-stream decode throughput estimate (memory-bound)."""

from __future__ import annotations

import pytest

from gpu4agents.core.throughput import estimate_decode_tok_s


def test_decode_tok_s_is_bandwidth_over_active_bytes_per_pass():
    # A 7B dense fp16 model on an RTX 4090 (~1008 GB/s): memory-bound decode
    # reads every active weight once per token, so tok/s ~= bw*eff / (params*bpp).
    tok_s = estimate_decode_tok_s(
        active_params_b=7.0, bytes_per_param=2.0, bandwidth_gbps=1008.0, efficiency=0.8
    )
    assert tok_s == pytest.approx(1008.0 * 0.8 / (7.0 * 2.0), rel=1e-6)
    assert 40 < tok_s < 80  # sanity: tens of tok/s, the right order of magnitude


def test_a_moe_with_few_active_params_is_much_faster_than_its_total():
    # Qwen3-30B-A3B: 30B total but ~3B active. Throughput tracks the ACTIVE count,
    # so it is ~10x a 30B-dense estimate on the same card.
    active = estimate_decode_tok_s(active_params_b=3.0, bytes_per_param=2.0, bandwidth_gbps=3350.0)
    dense = estimate_decode_tok_s(active_params_b=30.0, bytes_per_param=2.0, bandwidth_gbps=3350.0)
    assert active == pytest.approx(dense * 10, rel=1e-6)


def test_a_smaller_dtype_is_proportionally_faster():
    fp16 = estimate_decode_tok_s(active_params_b=7.0, bytes_per_param=2.0, bandwidth_gbps=1008.0)
    fp8 = estimate_decode_tok_s(active_params_b=7.0, bytes_per_param=1.0, bandwidth_gbps=1008.0)
    assert fp8 == pytest.approx(fp16 * 2, rel=1e-6)


def test_bad_inputs_raise():
    for kwargs in (
        {"active_params_b": 0, "bytes_per_param": 2.0, "bandwidth_gbps": 1000.0},
        {"active_params_b": 7.0, "bytes_per_param": 0, "bandwidth_gbps": 1000.0},
        {"active_params_b": 7.0, "bytes_per_param": 2.0, "bandwidth_gbps": 0},
    ):
        with pytest.raises(ValueError):
            estimate_decode_tok_s(**kwargs)
