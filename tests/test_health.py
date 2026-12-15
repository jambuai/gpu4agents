"""The readiness wait distinguishes a startup timeout from a fail-fast abort."""

from __future__ import annotations

import pytest

import gpu4agents.core.health as health
from gpu4agents.core.errors import HealthTimeout, RuntimeStartupError


def test_a_startup_timeout_is_a_health_timeout(monkeypatch):
    """A server that never answers before the deadline raises HealthTimeout, a
    kind of RuntimeStartupError the caller can tell apart from a crash."""
    monkeypatch.setattr(health.time, "sleep", lambda _s: None)
    monkeypatch.setattr(health, "probe", lambda url, timeout=5.0: (False, "RemoteProtocolError"))

    with pytest.raises(HealthTimeout) as caught:
        health.wait_for_healthy("http://x/health", timeout=0.0, interval=2.0)

    assert isinstance(caught.value, RuntimeStartupError)
    assert "did not become healthy" in str(caught.value)


def test_an_aborted_wait_is_a_plain_startup_error_not_a_timeout(monkeypatch):
    """should_abort fires because the process died: that is the config's fault,
    not the clock running out, so it must NOT look like a host timeout."""
    monkeypatch.setattr(health, "probe", lambda url, timeout=5.0: (False, "x"))

    with pytest.raises(RuntimeStartupError) as caught:
        health.wait_for_healthy(
            "http://x/health",
            timeout=5.0,
            should_abort=lambda: "the instance was stopped",
        )

    assert not isinstance(caught.value, HealthTimeout)
    assert "the instance was stopped" in str(caught.value)
