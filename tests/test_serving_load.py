"""`gpu status` surfaces serving load (requests + KV cache) from the watchdog probe."""

from __future__ import annotations

from gpu4agents.core.engine import _serving_load


def test_none_when_there_is_no_probe():
    assert _serving_load(None) is None
    assert _serving_load([]) is None


def test_reads_vllm_gauges_including_kv_cache():
    probe = {"values": {
        "vllm:num_requests_running": 2.0,
        "vllm:num_requests_waiting": 1.0,
        "vllm:gpu_cache_usage_perc": 0.43,
    }}
    out = _serving_load(probe)
    assert out == {"requests_running": 2, "requests_waiting": 1, "kv_cache_pct": 43.0}


def test_reads_llama_gauges():
    probe = {"values": {
        "llamacpp:requests_processing": 1.0,
        "llamacpp:requests_deferred": 0.0,
        "llamacpp:kv_cache_usage_ratio": 0.1,
    }}
    out = _serving_load(probe)
    assert out == {"requests_running": 1, "requests_waiting": 0, "kv_cache_pct": 10.0}


def test_kv_is_none_when_the_gauge_is_absent_but_requests_are_present():
    # An older watchdog that scrapes only request counts still reports load.
    out = _serving_load({"values": {"vllm:num_requests_running": 3.0}})
    assert out["requests_running"] == 3
    assert out["kv_cache_pct"] is None


def test_multi_endpoint_sums_requests_and_maxes_cache():
    probe = [
        {"name": "model", "values": {"vllm:num_requests_running": 2.0, "vllm:gpu_cache_usage_perc": 0.2}},
        {"name": "whisper", "values": {"vllm:num_requests_running": 1.0, "vllm:gpu_cache_usage_perc": 0.5}},
    ]
    out = _serving_load(probe)
    assert out["requests_running"] == 3
    assert out["kv_cache_pct"] == 50.0  # the busier endpoint


def test_probe_with_no_recognized_gauges_is_none():
    assert _serving_load({"values": {"some:other_metric": 1.0}}) is None
