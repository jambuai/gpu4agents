"""Measured decode throughput (`gpu benchmark`), summary math and the loop."""

from __future__ import annotations

import pytest

from gpu4agents.core.benchmark import run_benchmark, summarize


def test_tok_s_is_the_mean_of_per_request_rates():
    # 100 tok in 2s = 50 tok/s; 300 tok in 2s = 150 tok/s; mean 100.
    r = summarize([(100, 2.0), (300, 2.0)])
    assert r.requests == 2
    assert r.tok_s == 100.0
    assert r.per_request_tok_s == [50.0, 150.0]
    assert r.total_output_tokens == 400


def test_a_slow_request_is_not_hidden_by_fast_ones():
    # Mean-of-rates, not total/total: the 10 tok/s request pulls the mean down.
    r = summarize([(1000, 1.0), (10, 1.0)])
    assert r.tok_s == pytest.approx((1000 + 10) / 2)


def test_empty_or_instant_samples_are_dropped():
    r = summarize([(0, 1.0), (100, 2.0), (50, 0.0)])
    assert r.requests == 1  # only the (100, 2.0) sample counts
    assert r.tok_s == 50.0


def test_all_unusable_samples_raise():
    with pytest.raises(ValueError):
        summarize([(0, 1.0), (5, 0.0)])


def test_estimate_is_carried_through_for_comparison():
    r = summarize([(100, 1.0)], estimate_tok_s=142)
    assert r.estimate_tok_s == 142
    assert r.to_dict()["estimate_tok_s"] == 142


def test_run_benchmark_calls_the_endpoint_n_times():
    calls = []

    def once():
        calls.append(1)
        return (120, 1.0)

    r = run_benchmark(once, requests=3, estimate_tok_s=100)
    assert len(calls) == 3
    assert r.requests == 3
    assert r.tok_s == 120.0
    assert r.estimate_tok_s == 100


def test_run_benchmark_rejects_zero_requests():
    with pytest.raises(ValueError):
        run_benchmark(lambda: (1, 1.0), requests=0)


# -- engine wiring -----------------------------------------------------------


@pytest.fixture
def engine(config):
    from fakes import FakeProvider

    from gpu4agents.core.credentials import CredentialResolver
    from gpu4agents.core.engine import Engine

    return Engine(config, provider=FakeProvider(config, CredentialResolver(config.project_dir)))


def test_engine_benchmark_resolves_endpoint_and_runs(engine, monkeypatch):
    engine.config.runtime.engine = "vllm"
    state = engine.setup(wait=False)
    state.endpoint = "http://1.2.3.4:8000"
    monkeypatch.setattr(engine, "_observe", lambda: (state, False))

    out = engine.benchmark(requests=2, requester=lambda: (120, 1.0))
    assert out["tok_s"] == 120.0
    assert out["requests"] == 2
    assert out["endpoint"] == "http://1.2.3.4:8000"
    assert out["model"]


def test_engine_benchmark_refuses_without_a_machine(engine):
    from gpu4agents.core.errors import ConfigError

    with pytest.raises(ConfigError):
        engine.benchmark(requester=lambda: (1, 1.0))


def test_engine_benchmark_turns_http_errors_into_a_clean_error(engine, monkeypatch):
    # A dead or /v1/completions-less endpoint must surface a JambuError, never a
    # raw traceback - especially after `gpu setup --benchmark` already paid.
    import httpx

    from gpu4agents.core.errors import JambuError

    engine.config.runtime.engine = "vllm"
    state = engine.setup(wait=False)
    state.endpoint = "http://1.2.3.4:8000"
    monkeypatch.setattr(engine, "_observe", lambda: (state, False))

    def boom():
        raise httpx.ConnectError("connection refused")

    with pytest.raises(JambuError):
        engine.benchmark(requester=boom)


def test_engine_benchmark_turns_no_usable_samples_into_a_clean_error(engine, monkeypatch):
    from gpu4agents.core.errors import JambuError

    engine.config.runtime.engine = "vllm"
    state = engine.setup(wait=False)
    state.endpoint = "http://1.2.3.4:8000"
    monkeypatch.setattr(engine, "_observe", lambda: (state, False))

    # Every request returns zero tokens -> summarize() raises ValueError, which
    # the engine must convert rather than let bubble.
    with pytest.raises(JambuError):
        engine.benchmark(requester=lambda: (0, 1.0))
