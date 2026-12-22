"""Pre-rent guard: warn before renting a hybrid model with no max_num_seqs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fakes import FakeProvider

from gpu4agents.core.credentials import CredentialResolver
from gpu4agents.core.engine import Engine
from gpu4agents.core.model_inspect import hybrid_seqs_warning


# -- the pure helper ---------------------------------------------------------


def test_hybrid_with_unset_seqs_warns():
    w = hybrid_seqs_warning(is_hybrid=True, max_num_seqs=None, context_length=204800)
    assert w and "max_num_seqs" in w and "204800" in w


def test_hybrid_with_seqs_set_is_fine():
    assert hybrid_seqs_warning(is_hybrid=True, max_num_seqs=4, context_length=204800) is None


def test_dense_model_is_never_flagged():
    assert hybrid_seqs_warning(is_hybrid=False, max_num_seqs=None, context_length=204800) is None


# -- the setup guard ---------------------------------------------------------


@pytest.fixture
def engine(config):
    return Engine(config, provider=FakeProvider(config, CredentialResolver(config.project_dir)))


def _capture(engine):
    msgs: list = []
    engine.echo = lambda m: msgs.append(m)
    return msgs


def test_guard_warns_for_a_hybrid_with_unset_seqs(engine, monkeypatch):
    import gpu4agents.core.model_inspect as mi

    engine.config.runtime.engine = "vllm"
    engine.config.runtime.max_num_seqs = None
    engine.config.runtime.context_length = 204800
    monkeypatch.setattr(mi, "inspect_model",
                        lambda *a, **k: SimpleNamespace(is_hybrid_attention=True))
    msgs = _capture(engine)
    engine._warn_unbounded_hybrid_seqs()
    assert any("hybrid" in m and "max_num_seqs" in m for m in msgs)


def test_guard_is_silent_when_seqs_are_set(engine, monkeypatch):
    import gpu4agents.core.model_inspect as mi

    engine.config.runtime.engine = "vllm"
    engine.config.runtime.max_num_seqs = 8
    called = []
    monkeypatch.setattr(mi, "inspect_model", lambda *a, **k: called.append(1))
    msgs = _capture(engine)
    engine._warn_unbounded_hybrid_seqs()
    assert msgs == [] and called == []  # does not even inspect when already bounded


def test_guard_never_crashes_when_inspection_fails(engine, monkeypatch):
    import gpu4agents.core.model_inspect as mi

    engine.config.runtime.engine = "vllm"
    engine.config.runtime.max_num_seqs = None
    engine.config.runtime.context_length = 204800  # long enough to reach the inspection

    def boom(*a, **k):
        raise RuntimeError("no network")

    monkeypatch.setattr(mi, "inspect_model", boom)
    msgs = _capture(engine)
    engine._warn_unbounded_hybrid_seqs()  # must not raise
    assert msgs == []


def test_guard_skips_inspection_for_short_context(engine, monkeypatch):
    # The Mamba-cache OOM is a long-context problem: at a modest context the
    # inspection (an HF round trip on the rent hot path) is not worth doing.
    import gpu4agents.core.model_inspect as mi

    engine.config.runtime.engine = "vllm"
    engine.config.runtime.max_num_seqs = None
    engine.config.runtime.context_length = 8192
    called = []
    monkeypatch.setattr(mi, "inspect_model", lambda *a, **k: called.append(1))
    msgs = _capture(engine)
    engine._warn_unbounded_hybrid_seqs()
    assert msgs == [] and called == []


def test_guard_skips_non_vllm_engines(engine, monkeypatch):
    import gpu4agents.core.model_inspect as mi

    engine.config.runtime.engine = "llama"
    engine.config.runtime.max_num_seqs = None
    called = []
    monkeypatch.setattr(mi, "inspect_model", lambda *a, **k: called.append(1))
    engine._warn_unbounded_hybrid_seqs()
    assert called == []
