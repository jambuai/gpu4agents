"""Hold a machine open for background work that makes no endpoint requests.

Feedback 05: an orchestrated mission can keep executors and the orchestrator
busy for minutes with no request reaching the model endpoint (the agents are
thinking, reading files, waiting on each other). The idle watchdog must not
read that quiet as "nobody is using this" and destroy the machine underneath
the work. A lease workload, heartbeated for as long as the mission runs, keeps
the machine up; when the mission ends the lease ends and the normal idle rule
takes over.
"""

from __future__ import annotations

import pytest
from fakes import FakeProvider

from gpu4agents.core import policy
from gpu4agents.core.credentials import CredentialResolver
from gpu4agents.core.engine import Engine
from gpu4agents.core.errors import ConfigError


@pytest.fixture
def engine(config):
    provider = FakeProvider(config, CredentialResolver(config.project_dir))
    return Engine(config, provider=provider)


# -- the policy guarantee (what a lease has to buy) --------------------------


def _snap(now, idle_for, workloads):
    return policy.Snapshot(
        now=now,
        created_at=now - 10_000,
        session_started_at=now - 10_000,
        last_activity=now - idle_for,
        provider_state="ready",
        workloads=workloads,
    )


def test_a_live_lease_holds_past_idle_timeout_then_idle_shuts_down():
    cfg = policy.PolicyConfig(idle_timeout_s=900, auto_destroy=True, destroy_supported=True)
    now = 100_000.0
    lease = policy.Workload(
        id="lease", started_at=now - 5_000, last_heartbeat=now - 10, label="mission"
    )
    # No endpoint request for 5000s (>> the 900s idle timeout), but the lease
    # heartbeat is fresh: the machine stays up because work is in flight.
    held = policy.evaluate(_snap(now, 5_000, [lease]), cfg)
    assert not held.terminates and held.reason == "workload_active"

    # The mission finishes, so the lease ends. Now the idle timer runs, and
    # once it is past the timeout the machine is destroyed.
    released = policy.evaluate(_snap(now, 1_000, []), cfg)
    assert released.terminates and released.reason == policy.REASON_IDLE


def test_a_hard_cap_still_wins_over_a_live_lease():
    # A lease must not let a mission outrun max_lifetime (feedback 05, req 4).
    cfg = policy.PolicyConfig(
        idle_timeout_s=900, max_lifetime_s=3_600, auto_destroy=True, destroy_supported=True
    )
    now = 100_000.0
    lease = policy.Workload(
        id="lease", started_at=now - 5_000, last_heartbeat=now - 10, label="mission"
    )
    snap = _snap(now, 5_000, [lease])  # session_age 10_000s > max_lifetime 3_600s
    d = policy.evaluate(snap, cfg)
    assert d.terminates and d.reason == policy.REASON_MAX_LIFETIME


# -- the client side: acquire, renew and release the lease -------------------


def test_keepalive_refuses_when_no_machine_is_up(engine):
    with pytest.raises(ConfigError):
        engine.keepalive(60, sleeper=lambda s: None)


def test_keepalive_rejects_a_non_positive_duration(engine, monkeypatch):
    state = engine.setup(wait=False)
    monkeypatch.setattr(engine, "_observe", lambda: (state, False))
    with pytest.raises(ConfigError):
        engine.keepalive(0, sleeper=lambda s: None)


def test_keepalive_holds_a_lease_workload_then_releases_it(engine, monkeypatch):
    state = engine.setup(wait=False)
    monkeypatch.setattr(engine, "_observe", lambda: (state, False))

    held = []
    out = engine.keepalive(90, label="mission", sleeper=lambda s: held.append(s))

    assert held == [90]  # it held for the requested duration
    assert out["held_seconds"] == 90
    record = engine.store.load().workloads[out["workload_id"]]
    assert record.label == "mission"
    assert record.state == "finished"  # released when the hold ended


def test_lease_context_holds_a_workload_during_the_block(engine, monkeypatch):
    state = engine.setup(wait=False)
    monkeypatch.setattr(engine, "_observe", lambda: (state, False))

    with engine.lease(label="orchestrator") as record:
        assert record is not None
        assert engine.store.load().workloads[record.id].state == "running"

    assert engine.store.load().workloads[record.id].state == "finished"


def test_lease_is_a_noop_when_no_machine_is_up(engine):
    # Best effort: if there is nothing to hold, the mission still runs; the
    # lease just does not fire. It must not raise and break the mission.
    with engine.lease(label="orchestrator") as record:
        assert record is None


def test_lease_releases_even_when_the_block_raises(engine, monkeypatch):
    state = engine.setup(wait=False)
    monkeypatch.setattr(engine, "_observe", lambda: (state, False))

    record_id = None
    with pytest.raises(RuntimeError):
        with engine.lease(label="orchestrator") as record:
            record_id = record.id
            raise RuntimeError("mission crashed")

    assert engine.store.load().workloads[record_id].state == "failed"


def test_lease_is_a_noop_when_observe_itself_fails(engine, monkeypatch):
    # The lease reaches for state; if that reach throws, the held work must
    # still run (yield None), never crash because the holder could not look.
    def boom():
        raise RuntimeError("provider down")

    monkeypatch.setattr(engine, "_observe", boom)
    with engine.lease(label="orchestrator") as record:
        assert record is None


# -- the CLI command and the orchestrator auto-lease -------------------------


def test_keepalive_cli_rejects_a_zero_duration(monkeypatch):
    from typer.testing import CliRunner

    from gpu4agents.cli.main import app

    result = CliRunner().invoke(app, ["keepalive", "--for", "0"])
    assert result.exit_code != 0


def test_orchestrator_spawn_holds_a_lease_around_the_mission(monkeypatch):
    import types

    from typer.testing import CliRunner

    import gpu4agents.cli.claude as cc
    from gpu4agents.cli.main import app

    events: list = []

    class FakeLease:
        def __enter__(self):
            events.append("enter")
            return object()

        def __exit__(self, *exc):
            events.append("exit")
            return False

    class FakeEngine:
        def lease(self, label=""):
            events.append(("lease", label))
            return FakeLease()

    class FakeCtx:
        json = False

        def engine(self):
            return FakeEngine()

    monkeypatch.setattr(cc, "get_context", lambda ctx: FakeCtx())
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/claude")

    def fake_run(argv, **kwargs):
        events.append("run")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(cc.subprocess, "run", fake_run)

    result = CliRunner().invoke(app, ["spawn-claude", "--role", "orchestrator", "do the thing"])
    assert result.exit_code == 0
    # The lease is acquired and entered before the mission runs, and released
    # only after it returns.
    assert events[0][0] == "lease" and events[0][1].startswith("orchestrator:")
    assert events[1:] == ["enter", "run", "exit"]


def test_a_lease_failure_does_not_block_the_orchestrator_mission(monkeypatch):
    import types

    from typer.testing import CliRunner

    import gpu4agents.cli.claude as cc
    from gpu4agents.cli.main import app

    ran = []

    class FakeCtx:
        json = False

        def engine(self):
            raise RuntimeError("no project here")

    monkeypatch.setattr(cc, "get_context", lambda ctx: FakeCtx())
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/claude")
    monkeypatch.setattr(
        cc.subprocess, "run", lambda argv, **k: ran.append(True) or types.SimpleNamespace(returncode=0)
    )

    result = CliRunner().invoke(app, ["spawn-claude", "--role", "orchestrator", "do the thing"])
    assert result.exit_code == 0
    assert ran == [True]  # the mission ran despite the lease failing to acquire


def test_a_cap_hit_destruction_is_named_when_the_mission_fails(monkeypatch):
    import types

    from typer.testing import CliRunner

    import gpu4agents.cli.claude as cc
    from gpu4agents.cli.main import app

    class FakeEngine:
        def lease(self, label=""):
            return contextmanager_noop()

        def status(self):
            # The watchdog destroyed the machine on a hard cap mid-mission.
            return {"state": "destroyed", "decision": {"reason": "max_lifetime"}}

    class FakeCtx:
        json = False

        def engine(self):
            return FakeEngine()

    import contextlib

    def contextmanager_noop():
        return contextlib.nullcontext()

    err: list = []
    monkeypatch.setattr(cc, "get_context", lambda ctx: FakeCtx())
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/claude")
    monkeypatch.setattr(cc.err_console, "print", lambda *a, **k: err.append(" ".join(str(x) for x in a)))
    # The child failed because its endpoint died when the GPU was destroyed.
    monkeypatch.setattr(
        cc.subprocess, "run", lambda argv, **k: types.SimpleNamespace(returncode=1)
    )

    result = CliRunner().invoke(app, ["spawn-claude", "--role", "orchestrator", "do the thing"])
    assert result.exit_code == 1
    joined = "\n".join(err)
    assert "hard cap" in joined and "max_lifetime" in joined


def test_eta_reports_a_ready_machine_held_by_a_lease(engine, monkeypatch):
    # A live lease should turn eta's shutdown countdown into "held by N".
    import gpu4agents.core.engine as eng_mod

    engine.setup(wait=False)

    def observe():
        # Reload from the store each call (like the real _observe) so the lease
        # workload the `with` block registers is visible to the snapshot.
        fresh = engine.store.load()
        fresh.state = "ready"
        fresh.endpoint = "http://127.0.0.1:9"
        return (fresh, False)

    monkeypatch.setattr(engine, "_observe", observe)
    monkeypatch.setattr(eng_mod, "health_probe", lambda *a, **k: (True, ""))

    with engine.lease(label="mission"):
        payload = engine.eta()

    assert payload["held_workloads"] >= 1
    assert "held by" in (payload["next"] or "")
