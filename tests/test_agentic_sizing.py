"""KV-cache and agentic VRAM math: pure functions, no I/O."""

from __future__ import annotations

import pytest

from gpu4agents.core.agentic_sizing import agentic_vram_gb, kv_cache_gb


def test_kv_cache_scales_with_context_and_seqs():
    # Qwen2.5-7B-ish: 28 layers, 4 KV heads, head_dim 128, fp16 KV (2 bytes)
    one = kv_cache_gb(28, 4, 128, 32768, 1)
    assert round(one, 3) == round(2 * 28 * 4 * 128 * 32768 * 1 * 2 / 1e9, 3)
    assert kv_cache_gb(28, 4, 128, 32768, 8) == pytest.approx(one * 8)


def test_kv_cache_matches_independent_literal():
    # 2 (K and V) * 28 layers * 4 heads * 128 dim * 32768 tokens * 2 bytes = 1 879 048 192 bytes
    assert kv_cache_gb(28, 4, 128, 32768, 1) == pytest.approx(1.879048192)


def test_fp8_kv_cache_is_half_of_fp16():
    fp16 = kv_cache_gb(28, 4, 128, 32768, 1)
    fp8 = kv_cache_gb(28, 4, 128, 32768, 1, kv_bytes=1.0)
    assert fp8 == pytest.approx(fp16 / 2)


def test_agentic_vram_adds_weights_kv_overhead_over_util():
    v = agentic_vram_gb(
        weight_gb=15.0,
        n_layers=28,
        n_kv_heads=4,
        head_dim=128,
        context_length=32768,
        max_seqs=1,
        overhead_gb=2.0,
        util=0.9,
    )
    kv = kv_cache_gb(28, 4, 128, 32768, 1)
    assert round(v, 3) == round((15.0 + kv + 2.0) / 0.9, 3)


def test_rejects_nonpositive_dims():
    with pytest.raises(ValueError):
        agentic_vram_gb(15.0, 28, 4, 128, context_length=0, max_seqs=1)
    with pytest.raises(ValueError):
        agentic_vram_gb(15.0, 28, 4, 128, context_length=32768, max_seqs=0)


def test_rejects_negative_dims():
    with pytest.raises(ValueError):
        kv_cache_gb(28, 4, 128, context_length=32768, max_seqs=-1)
    with pytest.raises(ValueError):
        kv_cache_gb(28, 4, 128, context_length=-1, max_seqs=1)


def test_rejects_util_outside_zero_one():
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError):
            agentic_vram_gb(15.0, 28, 4, 128, context_length=32768, max_seqs=1, util=bad)
