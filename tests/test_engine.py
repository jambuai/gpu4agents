"""Orchestration: idempotency, reconciliation, cleanup, budget, the guard."""

from __future__ import annotations

import pytest
from fakes import FakeProvider

from gpu4agents.core.credentials import CredentialResolver
from gpu4agents.core.engine import Engine
from gpu4agents.core.errors import (
    AccountMismatchError,
    BudgetExceededError,
    ConfigError,
    ProviderError,
    ProvisioningError,
)
from gpu4agents.core.models import InstanceState
from gpu4agents.core.state import utc_now


@pytest.fixture
def engine(config):
    provider = FakeProvider(config, CredentialResolver(config.project_dir))
    return Engine(config, provider=provider)


def make_engine(config):
    provider = FakeProvider(config, CredentialResolver(config.project_dir))
    return Engine(config, provider=provider)


# Without a watchdog the CLI guard owns the idle rule; with one it defers to it
# (see test_engine_sessions.py::test_guard_leaves_idle_to_an_unreachable_watchdog).
LOCAL_IDLE = {"idle_timeout": "1m", "watchdog": {"enabled": False}}


# -- idempotency (spec section 23) ------------------------------------------


def test_setup_twice_does_not_create_two_instances(engine):
    first = engine.setup(wait=False)
    second = engine.setup(wait=False)
    assert first.instance_id == second.instance_id
    assert engine.provider.counter == 1


def test_setup_refuses_to_reuse_an_incompatible_instance(write_config):
    config = write_config()
    engine = make_engine(config)
    engine.setup(wait=False)

    changed = write_config(model={"id": "org/some-other-model"})
    other = make_engine(changed)
    other.provider.instances = engine.provider.instances
    with pytest.raises(ConfigError) as exc:
        other.setup(wait=False)
    assert "--recreate" in str(exc.value)


def test_recreate_replaces_the_instance(write_config):
    config = write_config()
    engine = make_engine(config)
    first = engine.setup(wait=False)
    second = engine.setup(wait=False, recreate=True)
    assert second.instance_id != first.instance_id
    assert ("destroy", first.instance_id) in engine.provider.calls


def test_stop_on_an_already_stopped_instance_succeeds(engine):
    engine.setup(wait=False)
    engine.stop()
    result = engine.stop()
    assert result["changed"] is False


def test_destroy_with_nothing_provisioned_succeeds(engine):
    assert engine.destroy()["changed"] is False


# -- reconciliation (spec section 18) ---------------------------------------


def test_status_repairs_state_when_the_instance_vanished(engine):
    state = engine.setup(wait=False)
    engine.provider.instances.clear()  # someone destroyed it in the web console

    payload = engine.status()
    assert payload["state"] == "none"
    assert engine.store.load().instance_id is None
    assert any(
        record["event"] == "state_reconciled" for record in engine.events.tail(limit=50)
    )


def test_reconciliation_marks_orphaned_workloads_failed(engine):
    state = engine.setup(wait=False)
    with engine.store.transaction() as stored:
        from gpu4agents.core.state import WorkloadRecord

        stored.workloads["w1"] = WorkloadRecord(id="w1", state="running")
    engine.provider.stop(engine.provider.instances[state.instance_id])

    engine.reconcile()
    assert engine.store.load().workloads["w1"].state == "failed"


# -- account fingerprint guard (B): don't mark another account's machine gone --


def _gone_with_recorded_account(engine, recorded="A"):
    """Set up: a provisioned machine that now reads as gone to the provider,
    with its account fingerprint recorded in state."""
    state = engine.setup(wait=False)
    engine.provider.instances.pop(state.instance_id, None)  # looks gone
    with engine.store.transaction() as s:
        s.provider_account_id = recorded
    return state


def test_reconcile_raises_on_account_mismatch(engine):
    _gone_with_recorded_account(engine, "A")
    engine.provider.account_id = lambda: "B"  # the current key is another account
    with pytest.raises(AccountMismatchError) as ei:
        engine.reconcile()
    assert ei.value.exit_code == 13
    assert engine.store.load().state != InstanceState.DESTROYED.value  # not rewritten


def test_reconcile_destroys_when_account_matches(engine):
    # Same account (a key rotation keeps the account id): the missing machine is
    # genuinely gone, so reconcile marks it DESTROYED as before.
    _gone_with_recorded_account(engine, "A")
    engine.provider.account_id = lambda: "A"
    engine.reconcile()
    assert engine.store.load().state == InstanceState.DESTROYED.value


def test_reconcile_destroys_when_account_id_unknown(engine):
    # The provider cannot report an id: degrade to the pre-0.22 behavior.
    _gone_with_recorded_account(engine, "A")
    engine.provider.account_id = lambda: None
    engine.reconcile()
    assert engine.store.load().state == InstanceState.DESTROYED.value


def test_assert_account_ignores_transient_error(engine):
    # A provider blip must not fabricate a mismatch.
    _gone_with_recorded_account(engine, "A")

    def boom():
        raise ProviderError("blip")

    engine.provider.account_id = boom
    engine.reconcile()  # no raise
    assert engine.store.load().state == InstanceState.DESTROYED.value


# -- failure cleanup (spec criterion 4) --------------------------------------


def test_failed_setup_cleans_up_partially_created_resources(engine):
    engine.provider.fail_setup = ProvisioningError("boom")
    with pytest.raises(ProvisioningError):
        engine.setup(wait=False)

    events = [record["event"] for record in engine.events.tail(limit=50)]
    assert "setup_failed" in events
    assert engine.store.load().instance_id is None


def test_an_interrupted_setup_does_not_leave_the_machine_billing(engine, monkeypatch):
    """Caught live: Ctrl-C during the image pull left the instance booting."""

    def interrupted(state=None, fresh_boot=False):
        raise KeyboardInterrupt

    monkeypatch.setattr(engine, "ensure_ready", interrupted)
    with pytest.raises(KeyboardInterrupt):
        engine.setup()

    assert engine.provider.instances == {}
    assert engine.store.load().instance_id is None


def test_cleanup_can_be_disabled(write_config):
    config = write_config(lifecycle={"cleanup_on_setup_failure": False})
    engine = make_engine(config)
    engine.provider.fail_setup = ProvisioningError("boom")
    with pytest.raises(ProvisioningError):
        engine.setup(wait=False)
    assert "cleanup_performed" not in [r["event"] for r in engine.events.tail(limit=50)]


# -- budget (spec section 17) ------------------------------------------------


def test_provisioning_above_the_hourly_budget_fails(write_config):
    config = write_config(budget={"max_hourly_cost_usd": 0.10})
    engine = make_engine(config)
    engine.provider.offer_price = 0.90
    with pytest.raises(BudgetExceededError) as exc:
        engine.setup(wait=False)
    assert "--allow-cost-override" in str(exc.value)
    assert engine.provider.counter == 0


def test_cost_override_provisions_anyway(write_config):
    config = write_config(budget={"max_hourly_cost_usd": 0.10})
    engine = make_engine(config)
    engine.provider.offer_price = 0.90
    state = engine.setup(wait=False, allow_cost_override=True)
    assert state.instance_id is not None


# -- guard (spec sections 10, 14) -------------------------------------------


def test_guard_stops_an_idle_unlocked_instance_and_records_the_reason(write_config):
    config = write_config(lifecycle=LOCAL_IDLE)
    engine = make_engine(config)
    state = engine.setup(wait=False)

    with engine.store.transaction() as stored:
        stored.last_activity = utc_now() - 3600
        stored.starting = False

    decision = engine.guard_tick()
    assert decision["action"] == "stop"
    assert decision["reason"] == "idle_timeout"

    guard_events = [
        r for r in engine.events.tail(limit=50) if r["event"] == "lifecycle_guard_triggered"
    ]
    assert guard_events and guard_events[-1]["reason"] == "idle_timeout"
    assert ("stop", state.instance_id) in engine.provider.calls


def test_guard_respects_an_active_lock(write_config):
    config = write_config(lifecycle=LOCAL_IDLE)
    engine = make_engine(config)
    engine.setup(wait=False)
    with engine.store.transaction() as stored:
        stored.last_activity = utc_now() - 3600
        stored.starting = False
    engine.lock(3600, reason="benchmark running")

    assert engine.guard_tick()["action"] == "none"


def test_expired_lock_stops_protecting(write_config):
    config = write_config(lifecycle=LOCAL_IDLE)
    engine = make_engine(config)
    engine.setup(wait=False)
    with engine.store.transaction() as stored:
        stored.last_activity = utc_now() - 3600
        stored.starting = False
        stored.locked = True
        stored.locked_until = utc_now() - 1

    assert engine.guard_tick()["action"] == "stop"


def test_indefinite_lock_is_refused_by_default(engine):
    engine.setup(wait=False)
    with pytest.raises(ConfigError):
        engine.lock(None)


def test_dry_run_guard_changes_nothing(write_config):
    config = write_config(lifecycle=LOCAL_IDLE)
    engine = make_engine(config)
    engine.setup(wait=False)
    with engine.store.transaction() as stored:
        stored.last_activity = utc_now() - 3600
        stored.starting = False

    assert engine.guard_tick(apply=False)["action"] == "stop"
    assert not [c for c in engine.provider.calls if c[0] == "stop"]


# -- validation --------------------------------------------------------------


def test_validation_flags_an_unbounded_lifecycle(write_config):
    config = write_config(lifecycle={"idle_timeout": None, "max_lifetime": None})
    result = make_engine(config).validate()
    assert not result.ok
    assert any("idle_timeout" in issue.message for issue in result.errors)


def test_validation_warns_when_the_watchdog_is_disabled(write_config):
    config = write_config(lifecycle={"watchdog": {"enabled": False}})
    result = make_engine(config).validate()
    assert any("watchdog" in (issue.field or "") for issue in result.warnings)


# -- workload environment ----------------------------------------------------


def test_workload_env_points_at_the_remote_runtime(engine):
    state = engine.setup(wait=False)
    state.endpoint = "http://127.0.0.1:9"
    env = engine.workload_env(state, "w1")
    assert env["JAMBU_GPU_ENDPOINT"] == "http://127.0.0.1:9"
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:9/v1"
    assert env["JAMBU_MODEL_ID"] == "empero-ai/Qwythos-9B-v2"
    assert env["JAMBU_WORKLOAD_ID"] == "w1"


def test_setup_locks_the_endpoint_with_a_generated_key(engine):
    state = engine.setup(wait=False)
    assert state.api_key and len(state.api_key) >= 40
    assert f"export VLLM_API_KEY='{state.api_key}'" in engine.provider.last_spec.onstart
    state.endpoint = "http://127.0.0.1:9"
    env = engine.workload_env(state, "w1")
    assert env["OPENAI_API_KEY"] == state.api_key


def test_each_instance_gets_its_own_key(engine):
    first = engine.setup(wait=False).api_key
    second = engine.setup(wait=False, recreate=True).api_key
    assert first != second


def test_a_configured_key_is_used_and_not_repeated_in_the_environment(write_config):
    engine = make_engine(write_config(runtime={"api_key": "my-key"}))
    state = engine.setup(wait=False)
    assert state.api_key == "my-key"
    assert "VLLM_API_KEY" not in engine.provider.last_spec.onstart
    # The server's arguments travel deflated inside the boot script.
    assert "--api-key my-key" in engine.runtime.launcher_script()
    assert engine.runtime.start_command() in engine.provider.last_spec.onstart


def test_an_instance_from_before_generated_keys_still_gets_a_client_key(engine):
    state = engine.setup(wait=False)
    state.api_key = None
    state.endpoint = "http://127.0.0.1:9"
    assert engine.workload_env(state, "w1")["OPENAI_API_KEY"] == "jambu-local"


def test_connection_is_what_a_client_needs(write_config):
    engine = make_engine(write_config(model={"id": "org/m", "served_name": "m"}))
    state = engine.setup(wait=False)
    state.endpoint = "http://1.2.3.4:5/"
    conn = engine.connection(state)
    assert conn["base_url"] == "http://1.2.3.4:5/v1"
    assert conn["api_key"] == state.api_key
    assert conn["model"] == "m"
    assert engine.workload_env(state, "w1")["JAMBU_MODEL_ID"] == "m"


def test_connection_without_an_instance_has_no_key(engine):
    from gpu4agents.core.state import RuntimeState

    conn = engine.connection(RuntimeState())
    assert conn["state"] == "none"
    assert conn["endpoint"] is None and conn["api_key"] is None


# -- provider isolation (spec criterion 2, 11) -------------------------------


def test_the_core_never_branches_on_a_provider_name():
    import pathlib

    core = pathlib.Path(__file__).resolve().parents[1] / "gpu4agents" / "core"
    offenders = []
    for path in core.rglob("*.py"):
        text = path.read_text()
        for needle in ('== "vast"', "== 'vast'", 'name == "vast"'):
            if needle in text:
                offenders.append(str(path))
    assert not offenders, f"core must not branch on provider names: {offenders}"


def test_a_new_provider_needs_only_the_contract(config):
    """The engine drives the fake provider end to end with zero core changes."""
    engine = make_engine(config)
    state = engine.setup(wait=False)
    assert state.provider == "fake"
    assert engine.status()["provider"] == "fake"
    assert engine.logs() == ["line one", "line two"]
    engine.destroy()
    assert engine.store.load().instance_id is None


# -- run flow (spec section 16) ---------------------------------------------


def test_run_executes_the_command_and_records_the_workload(engine, monkeypatch):
    state = engine.setup(wait=False)
    state.endpoint = "http://127.0.0.1:9"
    monkeypatch.setattr(engine, "ensure_ready", lambda: state)

    import sys

    assert engine.run([sys.executable, "-c", "print('hello')"], label="smoke") == 0

    stored = engine.store.load()
    record = list(stored.workloads.values())[-1]
    assert record.state == "finished"
    assert record.returncode == 0
    assert record.label == "smoke"

    events = [r["event"] for r in engine.events.tail(limit=50)]
    assert "workload_started" in events and "workload_finished" in events


def test_a_failing_workload_propagates_its_exit_code(engine, monkeypatch):
    from gpu4agents.core.errors import WorkloadFailed

    state = engine.setup(wait=False)
    monkeypatch.setattr(engine, "ensure_ready", lambda: state)

    import sys

    with pytest.raises(WorkloadFailed) as exc:
        engine.run([sys.executable, "-c", "import sys; sys.exit(3)"])
    assert exc.value.returncode == 3
    assert list(engine.store.load().workloads.values())[-1].state == "failed"


def test_the_instance_is_not_stopped_after_a_workload(engine, monkeypatch):
    """Sequential experiments reuse the instance; idle_timeout governs teardown."""
    state = engine.setup(wait=False)
    monkeypatch.setattr(engine, "ensure_ready", lambda: state)

    import sys

    engine.run([sys.executable, "-c", "pass"])
    assert engine.store.load().instance_id == state.instance_id
    assert not [call for call in engine.provider.calls if call[0] in ("stop", "destroy")]


def test_run_marks_activity_so_the_guard_sees_it(engine, monkeypatch):
    config_state = engine.setup(wait=False)
    monkeypatch.setattr(engine, "ensure_ready", lambda: config_state)

    import sys

    before = engine.store.load().last_activity
    engine.run([sys.executable, "-c", "pass"])
    assert engine.store.load().last_activity >= before


# -- billable-time bookkeeping (found live: `status` checked long after an
# instance auto-stopped kept reporting cost as if it billed the whole
# wall-clock gap, not just the time it was actually running) ----------------


def test_session_cost_stops_growing_once_the_instance_is_stopped(engine):
    """The instance actually stopped 15 simulated minutes after creation
    (running_since already cleared, billed_seconds closed at that point) -
    checking status hours of wall-clock time later must not add a cent.
    """
    state = engine.setup(wait=False)
    engine.provider.instances[state.instance_id].state = InstanceState.STOPPED
    with engine.store.transaction() as stored:
        stored.state = "stopped"
        stored.running_since = None  # already closed by an earlier reconcile
        stored.billed_seconds = 900.0  # ran for 15 real minutes before stopping
        stored.created_at = utc_now() - 99999  # then hours passed before anyone checked

    payload = engine.status()
    expected = engine.provider.offer_price * 900.0 / 3600.0
    assert payload["session_cost_usd"] == pytest.approx(expected, abs=0.01)


def test_stopping_a_running_instance_freezes_the_cost_at_the_stop_point(write_config):
    config = write_config()
    engine = make_engine(config)
    state = engine.setup(wait=False)
    with engine.store.transaction() as stored:
        stored.created_at = utc_now() - 10
        stored.running_since = stored.created_at  # ran for ~10s

    engine.stop()
    cost_at_stop = engine.store.load().session_cost_usd
    expected = engine.provider.offer_price * 10.0 / 3600.0
    assert cost_at_stop == pytest.approx(expected, abs=0.01)
    assert cost_at_stop > 0

    # Checking status again much later must not inflate it further.
    with engine.store.transaction() as stored:
        stored.created_at = utc_now() - 99999  # simulate a long time passing
    payload = engine.status()
    assert payload["session_cost_usd"] == pytest.approx(cost_at_stop, abs=0.01)


def test_setup_starts_the_billable_clock_immediately_not_at_the_next_reconcile(engine):
    state = engine.setup(wait=False)
    assert engine.store.load().running_since is not None


# -- the runtime image sets the CUDA floor ------------------------------------


def _engine(write_config, **overrides):
    config = write_config(**overrides)
    return Engine(config, provider=FakeProvider(config, CredentialResolver(config.project_dir)))


def test_the_spec_asks_for_the_cuda_the_image_needs(write_config):
    assert _engine(write_config).build_spec().gpu.cuda_min == "13.0"
    older = _engine(write_config, compute={"image": "vllm/vllm-openai:v0.29.0-cu129"})
    assert older.build_spec().gpu.cuda_min == "12.9"


def test_a_stricter_configured_cuda_floor_wins_and_a_looser_one_loses(write_config):
    strict = _engine(write_config, compute={"gpu": {"cuda_min": "13.1"}})
    assert strict.build_spec().gpu.cuda_min == "13.1"
    loose = _engine(write_config, compute={"gpu": {"cuda_min": "12.1"}})
    assert loose.build_spec().gpu.cuda_min == "13.0"


def test_an_image_of_unknown_cuda_keeps_the_configured_floor(write_config):
    custom = {"image": "someone/server:v2"}
    assert _engine(write_config, compute=custom).build_spec().gpu.cuda_min is None
    pinned = dict(custom, gpu={"cuda_min": "12.4"})
    assert _engine(write_config, compute=pinned).build_spec().gpu.cuda_min == "12.4"


def test_the_spec_floors_the_gpu_architecture_the_runtime_needs(write_config):
    # Default CUDA-13 vLLM image -> Ampere (8.0).
    assert _engine(write_config).build_spec().gpu.compute_cap_min == 8.0


def test_a_stricter_configured_compute_cap_wins_and_a_looser_one_loses(write_config):
    strict = _engine(write_config, compute={"gpu": {"compute_cap_min": 8.9}})
    assert strict.build_spec().gpu.compute_cap_min == 8.9  # e.g. force Ada
    loose = _engine(write_config, compute={"gpu": {"compute_cap_min": 7.0}})
    assert loose.build_spec().gpu.compute_cap_min == 8.0  # runtime floor still wins


def test_validate_warns_about_an_unpinned_image(write_config):
    for image in ("vllm/vllm-openai:latest", "vllm/vllm-openai"):
        result = _engine(write_config, compute={"image": image}).validate(check_provider=False)
        assert any("unpinned image" in issue.message for issue in result.warnings), image
    pinned = _engine(write_config).validate(check_provider=False)
    assert not any("unpinned image" in issue.message for issue in pinned.warnings)


def test_validate_previews_offers_with_the_image_cuda_floor(write_config):
    engine = _engine(write_config)
    seen = {}

    def _validate(config):
        seen["cuda_min"] = config.compute.gpu.cuda_min
        from gpu4agents.core.models import ValidationResult

        return ValidationResult()

    engine.provider.validate = _validate
    engine.validate()
    assert seen["cuda_min"] == "13.0"
    assert engine.config.compute.gpu.cuda_min is None  # the loaded config is untouched


def test_the_watchdog_learns_the_runtimes_pid_and_log(engine, monkeypatch):
    import json
    import re
    import base64
    import zlib

    script = engine._build_onstart("t" * 43)
    blob = re.search(r"echo '(\S+)' > /etc/jambu/watchdog.json.b85", script).group(1)
    config = json.loads(zlib.decompress(base64.b85decode(blob)))
    assert config["runtime_pid_path"] == "/var/run/jambu/vllm.pid"
    assert config["logs"] == {
        "runtime": "/var/log/jambu/vllm.log",
        "onstart": "/var/log/jambu/onstart.log",
        "watchdog": "/var/log/jambu/watchdog.log",
    }


# -- a model server that died at boot fails setup fast, with its log ----------


class _DeadRuntimeWatchdog:
    """A reachable watchdog reporting that the model server process is gone."""

    def __init__(self, alive=False):
        self.alive = alive
        self.log_requests = []

    def ping(self):
        return True

    def identify(self, *_args, **_kwargs):
        return {"ok": True}

    def mark_starting(self):
        return {"ok": True}

    def mark_ready(self):
        return {"ok": True}

    def ensure_extension(self, name, source):
        return False  # a watchdog from before the fetcher: the server downloads

    def fetch_status(self):
        return None

    def try_state(self):
        return {"starting": False, "runtime_alive": self.alive, "terminated": False}

    def events(self, limit=100):
        return []

    def logs(self, name="runtime", lines=200):
        self.log_requests.append((name, lines))
        return [
            "INFO starting vLLM API server",
            "RuntimeError: The NVIDIA driver on your system is too old "
            "(found version 12020). cuda>=13.0 required.",
        ][-lines:]


def test_a_dead_model_server_aborts_setup_with_its_log_and_cleans_up(engine, monkeypatch):
    import time as _time

    from gpu4agents.core.errors import RuntimeStartupError

    watchdog = _DeadRuntimeWatchdog()
    monkeypatch.setattr(engine, "beacon", lambda _state: watchdog)
    started = _time.time()
    with pytest.raises(RuntimeStartupError) as caught:
        engine.setup()
    assert _time.time() - started < 10, "must not wait out the 10m startup timeout"
    message = str(caught.value)
    assert "model server process exited" in message
    assert "NVIDIA driver on your system is too old" in message
    assert watchdog.log_requests[0] == ("runtime", 30)
    assert ("runtime", 300) in watchdog.log_requests  # kept before the cleanup
    # cleanup_on_setup_failure: the dead instance is not left billing
    assert any(call[0] == "destroy" for call in engine.provider.calls)
    assert engine.store.load().instance_id is None


def test_an_unknown_runtime_liveness_does_not_abort(engine, monkeypatch):
    """None (no pid file yet) and True keep waiting on the health probe."""
    for alive in (None, True):
        watchdog = _DeadRuntimeWatchdog(alive=alive)
        monkeypatch.setattr(engine, "beacon", lambda _state, w=watchdog: w)
        state = engine.setup(wait=False)
        assert engine._runtime_exited(state) is None
        assert watchdog.log_requests == []


# -- gpu logs: the instance's own files through the watchdog -----------------


def test_logs_default_to_the_runtime_log_when_the_watchdog_answers(engine, monkeypatch):
    engine.setup(wait=False)
    watchdog = _DeadRuntimeWatchdog()
    monkeypatch.setattr(engine, "beacon", lambda _state: watchdog)
    source, lines = engine.read_logs(limit=1)
    assert source == "runtime"
    assert lines == [watchdog.logs()[-1]]
    assert engine.read_logs(limit=5, source="onstart")[0] == "onstart"
    assert watchdog.log_requests[-1] == ("onstart", 5)
    assert engine.read_logs(source="provider") == ("provider", ["line one", "line two"])


def test_logs_fall_back_to_the_provider_when_the_watchdog_is_unreachable(engine):
    from gpu4agents.core.errors import StateError

    engine.setup(wait=False)  # the fake's watchdog endpoint refuses connections
    assert engine.read_logs() == ("provider", ["line one", "line two"])
    with pytest.raises(StateError, match="cannot read the watchdog log"):
        engine.read_logs(source="watchdog")
    with pytest.raises(ConfigError, match="unknown log source"):
        engine.read_logs(source="kernel")


# -- a bad host costs one attempt, not the setup ------------------------------
# Live: one RTX 3090 host could not reach Docker Hub (TLS handshake timeout,
# Vast status FAILED), another sat in `loading` pulling a 10 GB image past the
# startup timeout. Both were cleaned up, and both failed the whole setup.


def _booting(write_config, monkeypatch, lifecycle=None, **overrides):
    """An engine whose setup waits for real, minus the watchdog and the sleeps."""
    config = write_config(
        lifecycle=dict({"watchdog": {"enabled": False}}, **(lifecycle or {})), **overrides
    )
    lines: list[str] = []
    engine = Engine(
        config,
        provider=FakeProvider(config, CredentialResolver(config.project_dir)),
        echo=lines.append,
    )
    health_waits: list[float] = []

    def _healthy(url, timeout, **_kwargs):
        health_waits.append(timeout)

    monkeypatch.setattr("gpu4agents.core.engine.wait_for_healthy", _healthy)
    monkeypatch.setattr("gpu4agents.core.engine.time.sleep", lambda _seconds: None)
    return engine, lines, health_waits


def _events(engine, name):
    return [r for r in engine.events.tail(limit=200) if r["event"] == name]


def test_a_host_that_fails_to_boot_is_replaced_by_another_machine(write_config, monkeypatch):
    engine, lines, _ = _booting(write_config, monkeypatch)
    engine.provider.fail_first_hosts(1)

    state = engine.setup()

    assert state.state == InstanceState.READY.value
    assert state.instance_id == "i-2" and state.instance.host_id == "m2"
    assert list(engine.provider.instances) == ["i-2"], "never two instances alive"
    assert ("destroy", "i-1") in engine.provider.calls
    assert engine.provider.searches[-1] == ["m1"]
    assert (
        "! host m1 failed (Error response from daemon: Get "
        '"https://registry-1.docker.io/v2/": net/http: TLS handshake timeout); '
        "trying another machine (2/3)"
    ) in lines
    [failed] = _events(engine, "host_failed")
    assert failed["instance_id"] == "i-1" and failed["host_id"] == "m1"
    assert failed["attempt"] == 1 and "TLS handshake timeout" in failed["reason"]
    destroyed = _events(engine, "instance_destroyed")
    assert [(r["instance_id"], r["reason"]) for r in destroyed] == [("i-1", "host_failure")]
    assert engine.store.load().instance_id == "i-2"


def test_setup_gives_up_after_host_attempts_and_leaves_nothing_running(
    write_config, monkeypatch
):
    from gpu4agents.core.errors import HostFailure

    engine, _, _ = _booting(write_config, monkeypatch)
    engine.provider.fail_first_hosts(3)

    with pytest.raises(HostFailure) as caught:
        engine.setup()

    message = str(caught.value)
    assert "3 machines in a row failed to boot" in message
    assert "compute.host_attempts" in message
    assert "TLS handshake timeout" in message
    assert engine.provider.instances == {}
    assert engine.store.load().instance_id is None
    assert engine.provider.rented_hosts == ["m1", "m2", "m3"]
    assert [r["attempt"] for r in _events(engine, "host_failed")] == [1, 2, 3]
    assert _events(engine, "setup_failed")
    from gpu4agents.core.hosts import BadHosts

    # The last host too, not only the two that were replaced.
    assert sorted(BadHosts().recent("fake")) == ["m1", "m2", "m3"]


def test_a_failed_machine_is_never_rented_again(write_config, monkeypatch):
    engine, _, _ = _booting(write_config, monkeypatch, compute={"host_attempts": 4})
    engine.provider.fail_first_hosts(3, how="vanish")

    state = engine.setup()

    assert engine.provider.rented_hosts == ["m1", "m2", "m3", "m4"]
    assert state.instance.host_id == "m4"
    assert engine.provider.searches[-1] == ["m1", "m2", "m3"]
    assert list(engine.provider.instances) == [state.instance_id]


def test_a_stuck_image_pull_times_out_on_boot_timeout_not_startup_timeout(
    write_config, monkeypatch
):
    engine, lines, health_waits = _booting(
        write_config, monkeypatch, health={"boot_timeout": "1s", "startup_timeout": "7m"}
    )
    engine.provider.fail_first_hosts(1, how="loading")

    state = engine.setup()

    assert state.instance.host_id == "m2"
    assert (
        "! host m1 failed (image pull timed out after 1s); trying another machine (2/3)"
        in lines
    )
    # The model server's own wait is startup_timeout, untouched by the boot.
    assert health_waits == [420.0]


def _with_clock(monkeypatch, start=1_000_000.0):
    """Make the boot wait's sleeps advance a fake clock: minutes in no time."""
    clock = [start]
    monkeypatch.setattr("gpu4agents.core.engine.time.time", lambda: clock[0])
    monkeypatch.setattr(
        "gpu4agents.core.engine.time.sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )
    return clock


def test_a_frozen_image_pull_is_given_up_long_before_boot_timeout(write_config, monkeypatch):
    """Live: three hosts froze on one pull line until the 30-minute boot_timeout."""
    engine, lines, _ = _booting(write_config, monkeypatch)
    clock = _with_clock(monkeypatch)
    engine.provider.fail_first_hosts(1, how="loading")
    engine.provider.boot_message = lambda poll: (
        "995efd0b979d: Verifying Checksum" if poll < 20 else "067869a57bf4: Pull complete"
    )
    started = clock[0]

    state = engine.setup()

    assert state.instance.host_id == "m2"
    assert "! host m1 failed (image pull stalled for 10m); trying another machine (2/3)" in lines
    # Two minutes of progress, then ten without: replaced at about 12, not 30.
    assert 12 * 60 <= clock[0] - started < 13 * 60
    assert engine.provider.searches[-1] == ["m1"], "the stalled host is not rented again"


def test_a_pull_retrying_one_layer_counts_as_stalled(write_config, monkeypatch):
    engine, lines, _ = _booting(write_config, monkeypatch)
    clock = _with_clock(monkeypatch)
    engine.provider.fail_first_hosts(1, how="loading")
    engine.provider.boot_message = lambda poll: (
        f"60c68e5ca95a: Retrying in {1 + poll % 3} second{'s' if poll % 3 else ''}"
    )
    started = clock[0]

    engine.setup()

    assert "! host m1 failed (image pull stalled for 10m); trying another machine (2/3)" in lines
    assert 10 * 60 <= clock[0] - started < 11 * 60


def test_a_slow_pull_that_keeps_moving_waits_for_boot_timeout(write_config, monkeypatch):
    """A new layer every 8 minutes is slow, not stuck: only boot_timeout ends it."""
    engine, lines, _ = _booting(write_config, monkeypatch)
    clock = _with_clock(monkeypatch)
    engine.provider.fail_first_hosts(1, how="loading")
    engine.provider.boot_message = lambda poll: f"layer{poll * 6 // 480}: Pull complete"
    started = clock[0]

    engine.setup()

    assert "! host m1 failed (image pull timed out after 30m); trying another machine (2/3)" in lines
    assert clock[0] - started >= 30 * 60


def test_pull_stall_detection_can_be_turned_off(write_config, monkeypatch):
    engine, lines, _ = _booting(
        write_config, monkeypatch, health={"pull_stall_timeout": "off", "boot_timeout": "20m"}
    )
    _with_clock(monkeypatch)
    engine.provider.fail_first_hosts(1, how="loading")
    engine.provider.boot_message = lambda poll: "067869a57bf4: Pull complete"

    engine.setup()

    assert "! host m1 failed (image pull timed out after 20m); trying another machine (2/3)" in lines


def test_a_provider_that_reports_no_pull_progress_gets_the_whole_boot_timeout(write_config, monkeypatch):
    """RunPod says only STARTING while it pulls: ten quiet minutes are not a stall there."""
    from dataclasses import replace

    engine, lines, _ = _booting(write_config, monkeypatch)
    clock = _with_clock(monkeypatch)
    engine.provider.capabilities = replace(engine.provider.capabilities, boot_progress=False)
    engine.provider.fail_first_hosts(1, how="loading")
    engine.provider.boot_message = lambda poll: "STARTING"
    started = clock[0]

    engine.setup()

    assert "! host m1 failed (image pull timed out after 30m); trying another machine (2/3)" in lines
    assert clock[0] - started >= 30 * 60


def test_a_model_server_that_dies_is_not_blamed_on_the_host(engine, monkeypatch):
    from gpu4agents.core.errors import HostFailure, RuntimeStartupError

    monkeypatch.setattr(engine, "beacon", lambda _state: _DeadRuntimeWatchdog())
    with pytest.raises(RuntimeStartupError) as caught:
        engine.setup()

    assert not isinstance(caught.value, HostFailure)
    assert engine.provider.counter == 1, "the same config fails on every machine"
    assert not _events(engine, "host_failed")
    assert engine.provider.instances == {}


def test_each_replacement_offer_is_held_to_the_budget(write_config, monkeypatch):
    engine, _, _ = _booting(write_config, monkeypatch, budget={"max_hourly_cost_usd": 0.50})
    engine.provider.offer_price = 0.90
    engine.provider.host_prices = {"m1": 0.30}
    engine.provider.fail_first_hosts(1)

    with pytest.raises(BudgetExceededError):
        engine.setup()

    assert engine.provider.counter == 1
    assert engine.provider.instances == {}
    assert engine.store.load().instance_id is None


def test_without_cleanup_a_failed_host_is_kept_and_not_retried(write_config, monkeypatch):
    from gpu4agents.core.errors import HostFailure

    engine, _, _ = _booting(
        write_config, monkeypatch, lifecycle={"cleanup_on_setup_failure": False}
    )
    engine.provider.fail_first_hosts(1)

    with pytest.raises(HostFailure):
        engine.setup()

    assert engine.provider.counter == 1
    assert list(engine.provider.instances) == ["i-1"]


def test_the_remote_startup_grace_covers_the_boot_and_the_model_server(write_config):
    import base64
    import json
    import re
    import zlib

    def grace(**health):
        script = _engine(write_config, health=health)._build_onstart("t" * 43)
        blob = re.search(r"echo '(\S+)' > /etc/jambu/watchdog.json.b85", script).group(1)
        return json.loads(zlib.decompress(base64.b85decode(blob)))["startup_grace_s"]

    assert grace() == 30 * 60 + 10 * 60 + 300  # boot_timeout 30m by default
    assert grace(boot_timeout="20m", startup_timeout="5m") == 20 * 60 + 5 * 60 + 300


class _NetworkDeadRuntimeWatchdog(_DeadRuntimeWatchdog):
    """Live: vLLM died fetching weights - `httpx.RemoteProtocolError` from the hub."""

    def logs(self, name="runtime", lines=200):
        self.log_requests.append((name, lines))
        return [
            "  File \"huggingface_hub/utils/_http.py\", line 540, in _http_backoff_base",
            "httpx.RemoteProtocolError: Server disconnected without sending a response.",
        ][-lines:]


def test_a_model_download_killed_by_the_host_network_moves_to_another_host(engine, monkeypatch):
    from gpu4agents.core.errors import HostFailure

    monkeypatch.setattr(engine, "beacon", lambda _state: _NetworkDeadRuntimeWatchdog())
    with pytest.raises(HostFailure, match="Server disconnected"):
        engine.setup()

    assert engine.provider.counter == engine.config.compute.host_attempts
    assert len(_events(engine, "host_failed")) == engine.config.compute.host_attempts
    assert engine.provider.instances == {}


def test_a_startup_timeout_with_the_server_still_alive_moves_to_another_host(engine, monkeypatch):
    """Live: a 15 GB model never finished downloading within startup_timeout and
    the whole setup died on that host. A timeout while the server process is
    still alive is the host's fault (a slow pipe), so another host gets a turn."""
    from gpu4agents.core.errors import HealthTimeout, HostFailure

    # alive=None: the watchdog pings, and reports the model server has NOT exited.
    monkeypatch.setattr(engine, "beacon", lambda _state: _DeadRuntimeWatchdog(alive=None))

    def _timeout(url, timeout, **_kwargs):
        raise HealthTimeout(
            f"model server did not become healthy within {int(timeout)}s "
            f"({url}, last probe: RemoteProtocolError)."
        )

    monkeypatch.setattr("gpu4agents.core.engine.wait_for_healthy", _timeout)
    monkeypatch.setattr("gpu4agents.core.engine.time.sleep", lambda _seconds: None)

    with pytest.raises(HostFailure):
        engine.setup()

    assert engine.provider.counter == engine.config.compute.host_attempts
    assert len(_events(engine, "host_failed")) == engine.config.compute.host_attempts
    assert engine.provider.instances == {}


def test_a_startup_timeout_after_the_server_died_is_still_the_configs_fault(engine, monkeypatch):
    """A dead process is caught by should_abort before the deadline; but if a
    HealthTimeout ever surfaces with the process gone, it stays a plain startup
    error (exit 11), not a host rotation."""
    from gpu4agents.core.errors import HealthTimeout, HostFailure, RuntimeStartupError

    monkeypatch.setattr(engine, "beacon", lambda _state: _DeadRuntimeWatchdog(alive=False))

    def _timeout(url, timeout, **_kwargs):
        raise HealthTimeout("model server did not become healthy within 600s")

    monkeypatch.setattr("gpu4agents.core.engine.wait_for_healthy", _timeout)
    monkeypatch.setattr("gpu4agents.core.engine.time.sleep", lambda _seconds: None)

    with pytest.raises(RuntimeStartupError) as caught:
        engine.setup()

    assert not isinstance(caught.value, HostFailure)
    assert engine.provider.counter == 1, "a config fault fails on every machine"
    assert not _events(engine, "host_failed")


def test_failed_hosts_are_remembered_by_the_next_setup(write_config, monkeypatch):
    from gpu4agents.core.errors import HostFailure
    from gpu4agents.core.hosts import BadHosts

    engine, _, _ = _booting(write_config, monkeypatch)
    engine.provider.fail_first_hosts(1)
    engine.setup()
    assert BadHosts().recent("fake") == ["m1"]
    engine.destroy()

    # A fresh setup, even with no failures scripted, never rents m1 again.
    engine.provider.failing_hosts = set()
    engine.setup()
    hosts = [i.host_id for i in engine.provider.instances.values()]
    assert hosts and "m1" not in hosts


def test_bad_hosts_expire(tmp_path):
    from gpu4agents.core.hosts import BadHosts

    memory = BadHosts(tmp_path / "bad.json", ttl_s=60)
    memory.mark("vast", "150616", "image pull timed out", now=1000.0)
    assert memory.recent("vast", now=1030.0) == ["150616"]
    assert memory.recent("vast", now=1061.0) == []
    (tmp_path / "bad.json").write_text("{not json")
    assert memory.recent("vast") == []  # a corrupt file never blocks a setup


def test_status_reads_through_a_setup_holding_the_lock(engine, monkeypatch):
    """A setup holds the lock for the whole boot; status must not fail for 15 minutes."""
    from gpu4agents.core import engine as engine_mod
    from gpu4agents.core.errors import LockBusy
    from gpu4agents.core.state import StateStore

    engine.setup(wait=False)
    monkeypatch.setattr(engine_mod, "READ_LOCK_WAIT_S", 0.2)
    other = StateStore(engine.config.state_dir)
    with other.process_lock():
        payload = engine.status()
        assert payload["busy"] is True
        assert payload["instance_id"] == engine.store.load().instance_id
        with pytest.raises(LockBusy) as busy:
            with StateStore(engine.config.state_dir).process_lock(timeout=0.2):
                pass
        assert busy.value.exit_code == 12
    assert engine.status()["busy"] is False


def test_pool_engine_uses_its_own_state_dir_and_slot_label(config, tmp_path):
    import re

    provider = FakeProvider(config, CredentialResolver(config.project_dir))
    eng = Engine(config, provider=provider, state_dir=tmp_path / "pool" / "s1", slot="s1")
    assert eng.store.dir == tmp_path / "pool" / "s1"
    assert eng.slot == "s1"
    eng.setup(wait=False)
    labels = [i.label for i in provider.instances.values()]
    assert len(labels) == 1 and re.match(r"^jambu-.+-s1-[0-9a-f]{6}$", labels[0])


def test_queue_mode_policy_drops_lifetime_and_session_budget(write_config, tmp_path):
    cfg = write_config(
        queue={"max_machine_lifetime": "2h"},
        budget={"max_session_cost_usd": 5},
        lifecycle={"max_lifetime": "1h"},
    )
    provider = FakeProvider(cfg, CredentialResolver(cfg.project_dir))
    pooled = Engine(cfg, provider=provider, state_dir=tmp_path / "p", slot="s1").policy_config()
    assert pooled.max_lifetime_s == 7200
    assert pooled.max_session_cost_usd is None
    assert pooled.deadline_enforced is True
    plain = Engine(cfg, provider=provider).policy_config()
    assert plain.max_session_cost_usd == 5
    assert plain.max_lifetime_s == 3600
    assert plain.deadline_enforced is False


def test_slot_must_be_label_safe(config, tmp_path):
    provider = FakeProvider(config, CredentialResolver(config.project_dir))
    for bad in ("S1", "a-b", "", "x y"):
        with pytest.raises(ValueError):
            Engine(config, provider=provider, state_dir=tmp_path / "p", slot=bad)


def test_set_deadline_goes_through_the_engine_to_the_watchdog(config, tmp_path):
    provider = FakeProvider(config, CredentialResolver(config.project_dir))
    eng = Engine(config, provider=provider)
    eng.setup(wait=False)
    sent = []

    class Client:
        def __getattr__(self, name):
            return lambda *a, **k: None

        def set_deadline(self, until):
            sent.append(until)
            return {"ok": True, "deadline_at": until + 1}

    eng.beacon = lambda state: Client()
    assert eng.set_deadline(5000.0) == 5001.0
    assert sent == [5000.0]


# -- services: deploy and reconcile a set of model servers -------------------

import types  # noqa: E402

_HF_SVC = {
    "name": "transcription",
    "model": {"id": "openai/whisper-large-v3", "task": "transcription"},
    "runtime": {"engine": "hf", "port": 8001},
}


def test_service_runtimes_excludes_vllm_primary(write_config):
    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    eng = make_engine(config)
    assert [name for name, _ in eng._service_runtimes()] == ["transcription"]


def test_service_runtimes_includes_hf_primary(write_config):
    config = write_config(
        model={"id": "org/chat", "task": "chat"},
        runtime={"engine": "hf", "port": 8000},
        services=[_HF_SVC],
    )
    eng = make_engine(config)
    assert sorted(name for name, _ in eng._service_runtimes()) == ["model", "transcription"]


def _spec():
    return types.SimpleNamespace(directory="dir", command="cmd", setup=None, env={}, exclude=[])


def _running_job(jid, name, digest):
    return {"id": jid, "service": True, "state": "running", "label": f"service:{name}", "digest": digest}


class _FakeJobs:
    def __init__(self, running):
        self._running = running
        self.cancelled = []

    def ensure_runner(self):
        pass

    def list(self):
        return list(self._running)

    def cancel(self, jid):
        self.cancelled.append(str(jid))

    def info(self, jid):
        return {"state": "done"}


class _FakeClient:
    def __init__(self):
        self.started = False

    def mark_starting(self):
        self.started = True


def _setup_deploy(engine, monkeypatch, running, wanted):
    client = _FakeClient()
    jobs = _FakeJobs(running)
    submitted = []
    _setup_deploy.paths = {}
    monkeypatch.setattr(engine, "beacon", lambda _s: client)
    monkeypatch.setattr("gpu4agents.core.engine.JobClient", lambda _c: jobs)
    monkeypatch.setattr(engine, "_wanted_services", lambda _s: wanted)
    monkeypatch.setattr(engine, "_wait_job_end", lambda *a, **k: None)
    monkeypatch.setattr(engine.store, "save", lambda _s: None)

    def _fake_submit(state, j, directory, command, *, setup, env, exclude, label,
                     service, digest, pid_path=None, log_path=None):
        submitted.append((label, digest))
        _setup_deploy.paths[label] = (pid_path, log_path)
        return {"id": f"new-{label}"}

    monkeypatch.setattr(engine, "_submit", _fake_submit)
    return client, jobs, submitted


def _dummy_state():
    return types.SimpleNamespace(model_id=None)


def test_deploy_services_starts_each_missing(engine, monkeypatch):
    wanted = [("model", _spec(), "d1"), ("transcription", _spec(), "d2")]
    client, jobs, submitted = _setup_deploy(engine, monkeypatch, running=[], wanted=wanted)
    ids = engine._deploy_service(_dummy_state())
    assert {lbl for lbl, _ in submitted} == {"service:model", "service:transcription"}
    assert client.started is True
    assert set(ids) == {"new-service:model", "new-service:transcription"}


def test_deploy_services_leaves_matching_running(engine, monkeypatch):
    running = [_running_job("j1", "model", "d1")]
    wanted = [("model", _spec(), "d1"), ("transcription", _spec(), "d2")]
    client, jobs, submitted = _setup_deploy(engine, monkeypatch, running, wanted)
    ids = engine._deploy_service(_dummy_state())
    assert jobs.cancelled == []
    assert {lbl for lbl, _ in submitted} == {"service:transcription"}
    assert "j1" in ids


def test_deploy_services_restarts_on_digest_change(engine, monkeypatch):
    running = [_running_job("j1", "transcription", "old")]
    wanted = [("transcription", _spec(), "new")]
    client, jobs, submitted = _setup_deploy(engine, monkeypatch, running, wanted)
    engine._deploy_service(_dummy_state())
    assert jobs.cancelled == ["j1"]
    assert {lbl for lbl, _ in submitted} == {"service:transcription"}


def test_deploy_services_stops_removed(engine, monkeypatch):
    running = [_running_job("j1", "model", "d1"), _running_job("j2", "oldasr", "dx")]
    wanted = [("model", _spec(), "d1")]
    client, jobs, submitted = _setup_deploy(engine, monkeypatch, running, wanted)
    engine._deploy_service(_dummy_state())
    assert jobs.cancelled == ["j2"]
    assert submitted == []


# -- services: port aggregation, endpoint map, secondary waits ---------------

from gpu4agents.core.errors import RuntimeStartupError  # noqa: E402
from gpu4agents.core.models import Endpoint, Instance  # noqa: E402
from gpu4agents.core.state import RuntimeState  # noqa: E402


def _instance_with(endpoints):
    inst = Instance(id="i1", provider="vast")
    for name, (url, port) in endpoints.items():
        inst.endpoints[name] = Endpoint(name=name, url=url, internal_port=port, external_port=port)
    return inst


def _state_with(endpoints):
    state = RuntimeState(instance_id="i1", endpoint="http://host:8000")
    state.instance = _instance_with(endpoints)
    return state


def test_ports_include_service_ports(write_config):
    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    assert 8001 in make_engine(config)._ports()


def test_endpoint_map_lists_all_endpoints(write_config):
    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    eng = make_engine(config)
    eps = eng.endpoint_map(_state_with({"transcription": ("http://host:8001", 8001)}))
    assert [e["name"] for e in eps] == ["model", "transcription"]
    assert eps[0]["is_primary"] and eps[0]["base_url"] == "http://host:8000/v1"
    assert eps[1]["base_url"] == "http://host:8001/v1" and eps[1]["engine"] == "hf"


def test_connection_includes_endpoints(write_config):
    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    eng = make_engine(config)
    conn = eng.connection(_state_with({"transcription": ("http://host:8001", 8001)}))
    assert [e["name"] for e in conn["endpoints"]] == ["model", "transcription"]


def test_wait_secondary_endpoint_missing_port_raises(write_config):
    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    eng = make_engine(config)
    with pytest.raises(RuntimeStartupError) as exc:
        eng._wait_secondary_endpoints(_state_with({}))
    assert "transcription" in str(exc.value)


def test_wait_secondary_failure_shows_its_own_log(write_config, monkeypatch):
    # When a secondary never answers health, the error must carry THAT endpoint's
    # log, not the primary's (which may have come up fine) — otherwise the user
    # is blind to why the secondary died.
    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    eng = make_engine(config)

    def _boom(*a, **k):
        raise RuntimeStartupError("last probe: ConnectError")

    monkeypatch.setattr("gpu4agents.core.engine.wait_for_healthy", _boom)

    class _Beacon:
        def logs(self, name="runtime", lines=200):
            return ["whisper OOM at layer 3"] if name == "transcription" else ["primary fine"]

        def try_request(self, *a, **k):
            return None

    monkeypatch.setattr(eng, "beacon", lambda _s: _Beacon())

    with pytest.raises(RuntimeStartupError) as exc:
        eng._wait_secondary_endpoints(_state_with({"transcription": ("http://host:8001", 8001)}))
    msg = str(exc.value)
    assert "transcription" in msg and "whisper OOM at layer 3" in msg
    assert "primary fine" not in msg


def test_a_service_that_exited_fails_the_wait_at_once_with_its_log(write_config, monkeypatch):
    # A server killed for memory never answers health; waiting out the whole
    # startup timeout bills the machine for nothing. The wait must see the job end.
    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    eng = make_engine(config)

    class _Beacon:
        def logs(self, name="runtime", lines=200):
            return ["Killed python3 server.py"] if name == "transcription" else ["primary fine"]

        def try_request(self, *a, **k):
            return None

    class _Jobs:
        def __init__(self, _c):
            pass

        def list(self):
            return [{"id": "j1", "service": True, "label": "service:transcription", "state": "failed"}]

    monkeypatch.setattr(eng, "beacon", lambda _s: _Beacon())
    monkeypatch.setattr("gpu4agents.core.engine.JobClient", _Jobs)
    monkeypatch.setattr(eng, "_instance_gone", lambda _s: None)
    # health never answers; only the abort check can end the wait
    monkeypatch.setattr("gpu4agents.core.health.time.sleep", lambda _s: None)
    with pytest.raises(RuntimeStartupError) as exc:
        eng._wait_secondary_endpoints(_state_with({"transcription": ("http://127.0.0.1:9", 9)}))
    assert "transcription" in str(exc.value) and "Killed" in str(exc.value)


def test_read_logs_accepts_a_service_endpoint_name(write_config):
    # `gpu logs --source <service>` must be able to reach a secondary's own log.
    from gpu4agents.core.errors import StateError

    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    eng = make_engine(config)
    # an unknown source is rejected and the message names the service endpoint
    with pytest.raises(ConfigError, match="transcription"):
        eng.read_logs(source="nope")
    # the service name passes the whitelist (it then fails only for lack of an
    # instance, not as an unknown source)
    with pytest.raises(StateError):
        eng.read_logs(source="transcription")


# -- services: gpu run --endpoint targets a named endpoint -------------------


def test_workload_env_targets_named_endpoint(write_config):
    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    eng = make_engine(config)
    state = _state_with({"transcription": ("http://host:8001", 8001)})
    env = eng.workload_env(state, "w1", "transcription")
    assert env["OPENAI_BASE_URL"] == "http://host:8001/v1"
    assert env["JAMBU_MODEL_ID"] == "openai/whisper-large-v3"
    primary = eng.workload_env(state, "w1")
    assert primary["OPENAI_BASE_URL"] == "http://host:8000/v1"


def test_run_unknown_endpoint_errors_without_provisioning(write_config, monkeypatch):
    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    eng = make_engine(config)
    provisioned = []
    monkeypatch.setattr(eng, "ensure_ready", lambda: provisioned.append(True))
    with pytest.raises(ConfigError) as exc:
        eng.run(["echo", "hi"], endpoint_name="nope")
    assert "nope" in str(exc.value) and "transcription" in str(exc.value)
    assert provisioned == []


# -- services: per-endpoint pid/log paths (no clobbering the primary) --------


def test_endpoint_runtime_paths_primary_vs_secondary(write_config):
    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    eng = make_engine(config)
    # primary keeps the runtime's own paths (so runtime_alive/`gpu logs runtime`
    # still judge the primary)
    pid, log = eng._endpoint_runtime_paths("model")
    assert pid == eng.runtime.runtime_pid_path() and log == eng.runtime.runtime_log_path()
    # a secondary gets its own log and writes no runtime pid
    pid2, log2 = eng._endpoint_runtime_paths("transcription")
    assert pid2 is None and log2 == "/var/log/jambu/service-transcription.log"


def test_deploy_passes_distinct_paths_per_endpoint(engine, monkeypatch):
    wanted = [("model", _spec(), "d1"), ("transcription", _spec(), "d2")]
    _setup_deploy(engine, monkeypatch, running=[], wanted=wanted)
    engine._deploy_service(_dummy_state())
    paths = _setup_deploy.paths
    # the primary writes the runtime pid; the secondary writes none and its own log
    assert paths["service:model"] == (engine.runtime.runtime_pid_path(), engine.runtime.runtime_log_path())
    assert paths["service:transcription"] == (None, "/var/log/jambu/service-transcription.log")


# -- services: onstart carries `probes`, never a redundant `activity_probe` --
#
# probe_specs() on the agent side (watchdog/agent_body.py) prefers `probes`
# and only falls back to the singular `activity_probe` when `probes` is
# absent — so once `probes` is populated, a parallel `activity_probe` is
# never read. It still costs bytes in a script a provider size-caps (Vast:
# 16 KB) to transmit (see test_vast_provider.py's analogous VAST_API_BASE
# fix) — exactly the margin a services config is short on.


def _onstart_agent_config(script: str) -> dict:
    import base64
    import json
    import re
    import zlib

    blob = re.search(r"echo '(\S+)' > /etc/jambu/watchdog.json.b85", script).group(1)
    return json.loads(zlib.decompress(base64.b85decode(blob)))


def test_onstart_sends_probes_not_activity_probe_with_services(write_config):
    config = write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC])
    eng = make_engine(config)
    script = eng._build_onstart("t" * 43)
    agent_config = _onstart_agent_config(script)
    assert "activity_probe" not in agent_config
    assert [p["name"] for p in agent_config["probes"]] == ["model", "transcription"]


def test_onstart_sends_activity_probe_without_services(write_config):
    config = write_config()
    eng = make_engine(config)
    script = eng._build_onstart("t" * 43)
    agent_config = _onstart_agent_config(script)
    assert "probes" not in agent_config
    assert agent_config["activity_probe"]["url"]


def test_onstart_created_at_has_no_fractional_seconds(write_config):
    """created_at only ever feeds age/uptime math in whole-second policy fields
    (idle_timeout_s, max_lifetime_s) - sub-second digits are noise that doesn't
    compress, in a script a provider (Vast: 16 KB) size-caps."""
    config = write_config()
    eng = make_engine(config)
    script = eng._build_onstart("t" * 43)
    agent_config = _onstart_agent_config(script)
    assert agent_config["created_at"] == int(agent_config["created_at"])


# -- policy sync: gpu.yaml edits must reach a live watchdog (feedback #1) -------


class _RecordingWatchdog:
    """A reachable watchdog: remembers its policy, records identify(), and
    answers enough of the beacon surface to drive reconcile/status/ensure_ready."""

    def __init__(self, remote_policy: dict, decision: dict | None = None):
        self._policy = dict(remote_policy)
        self.decision = decision
        self.identify_calls: list[dict] = []

    def ping(self):
        return True

    def try_state(self):
        state = {
            "policy": dict(self._policy),
            "starting": False,
            "runtime_alive": True,
            "terminated": False,
        }
        if self.decision is not None:
            state["decision"] = dict(self.decision)
        return state

    def identify(self, instance_id, hourly_cost_usd=None, policy=None):
        self.identify_calls.append(
            {"instance_id": instance_id, "hourly_cost_usd": hourly_cost_usd, "policy": policy}
        )
        if policy:
            self._policy.update(policy)
        return {"ok": True, "policy_changes": {}}

    def events(self, limit=100):
        return []

    def fetch_status(self):
        return None

    def mark_starting(self):
        return {"ok": True}

    def mark_ready(self):
        return {"ok": True}

    def ensure_extension(self, name, source):
        return False

    def logs(self, name="runtime", lines=200):
        return []


def test_sync_watchdog_policy_pushes_only_the_changed_fields(write_config, monkeypatch):
    config = write_config(budget={"max_session_cost_usd": 10.0})
    engine = make_engine(config)
    state = engine.setup(wait=False)
    remote = engine.policy_config(state.hourly_cost_usd).to_dict()
    remote["max_session_cost_usd"] = 5.0  # the machine still holds the old cap
    watchdog = _RecordingWatchdog(remote)
    monkeypatch.setattr(engine, "beacon", lambda _s: watchdog)

    result = engine.sync_watchdog_policy(state)

    assert watchdog.identify_calls[-1]["policy"] == {"max_session_cost_usd": 10.0}
    assert result["changed"] == {"max_session_cost_usd": {"old": 5.0, "new": 10.0}}
    assert any(e["event"] == "policy_synced" for e in engine.events.tail(limit=20))


def test_sync_watchdog_policy_is_a_noop_when_already_in_sync(write_config, monkeypatch):
    config = write_config(budget={"max_session_cost_usd": 10.0})
    engine = make_engine(config)
    state = engine.setup(wait=False)
    remote = engine.policy_config(state.hourly_cost_usd).to_dict()
    watchdog = _RecordingWatchdog(remote)
    monkeypatch.setattr(engine, "beacon", lambda _s: watchdog)

    result = engine.sync_watchdog_policy(state)

    assert result["changed"] == {}
    assert watchdog.identify_calls == []  # nothing to push


def test_ensure_ready_reconciles_the_watchdog_policy(write_config, monkeypatch):
    """The reported bug's real fix: ensure_ready is the common chokepoint for
    reuse, restart-from-stopped and run/job/pool bring-up, so the sync lives
    there and runs even if the later runtime wait fails. Proven end to end with
    the real diff and push against a recording watchdog."""
    config = write_config(budget={"max_session_cost_usd": 10.0})
    engine = make_engine(config)
    state = engine.setup(wait=False)
    remote = engine.policy_config(state.hourly_cost_usd).to_dict()
    remote["max_session_cost_usd"] = 5.0  # the machine still holds the old cap
    watchdog = _RecordingWatchdog(remote)
    monkeypatch.setattr(engine, "beacon", lambda _s: watchdog)
    # Isolate the policy sync from the real boot/health machinery.
    monkeypatch.setattr(engine, "_wait_running", lambda s, **k: s.instance)
    monkeypatch.setattr(engine, "_connect_watchdog", lambda s: None)
    monkeypatch.setattr(engine, "_start_fetch", lambda s: None)
    monkeypatch.setattr(engine, "_wait_runtime", lambda s: None)
    monkeypatch.setattr(engine, "_deploy_service", lambda s: None)
    monkeypatch.setattr(engine, "_pull_watchdog_events", lambda s: None)

    engine.ensure_ready(state=state)

    assert watchdog._policy["max_session_cost_usd"] == 10.0
    assert watchdog.identify_calls[-1]["policy"] == {"max_session_cost_usd": 10.0}


def test_status_payload_flags_policy_drift(write_config, monkeypatch):
    config = write_config(budget={"max_session_cost_usd": 10.0})
    engine = make_engine(config)
    state = engine.setup(wait=False)
    remote = engine.policy_config(state.hourly_cost_usd).to_dict()
    remote["max_session_cost_usd"] = 5.0
    monkeypatch.setattr(engine, "beacon", lambda _s: _RecordingWatchdog(remote))

    payload = engine.status()

    assert ["max_session_cost_usd", 10.0, 5.0] in payload["policy_drift"]
    assert payload["policy_drift_fix"] == "gpu policy sync"


def test_status_has_no_false_drift_when_idle_blind(write_config, monkeypatch):
    """Regression: the idle-blind shim blanks idle_timeout for the decision; it
    must not read as drift against the machine."""
    config = write_config(budget={"max_session_cost_usd": 10.0})
    engine = make_engine(config)
    state = engine.setup(wait=False)
    remote = engine.policy_config(state.hourly_cost_usd).to_dict()  # equal to local
    monkeypatch.setattr(engine, "beacon", lambda _s: _RecordingWatchdog(remote))
    monkeypatch.setattr(engine, "_idle_blind", lambda s: True)

    payload = engine.status()

    assert payload["policy_drift"] == []


def test_policy_sync_saves_reconciled_state_when_the_instance_vanished(engine):
    """Regression: policy_sync must reconcile under the lock and persist, like
    every other mutating command."""
    engine.setup(wait=False)
    engine.provider.instances.clear()  # destroyed out of band

    result = engine.policy_sync()

    assert result["reason"] == "no_instance"
    assert engine.store.load().instance_id is None


def test_sync_watchdog_policy_lowers_a_cap_too(write_config, monkeypatch):
    """Acceptance: the test must cover raising AND lowering a live cap."""
    config = write_config(budget={"max_session_cost_usd": 5.0})
    engine = make_engine(config)
    state = engine.setup(wait=False)
    remote = engine.policy_config(state.hourly_cost_usd).to_dict()
    remote["max_session_cost_usd"] = 20.0  # the machine holds a looser cap
    watchdog = _RecordingWatchdog(remote)
    monkeypatch.setattr(engine, "beacon", lambda _s: watchdog)

    result = engine.sync_watchdog_policy(state)

    assert watchdog.identify_calls[-1]["policy"] == {"max_session_cost_usd": 5.0}
    assert result["changed"] == {"max_session_cost_usd": {"old": 20.0, "new": 5.0}}


def test_sync_watchdog_policy_tolerates_a_nondict_state(write_config, monkeypatch):
    """A watchdog that answers with an odd body must not crash setup."""
    config = write_config(budget={"max_session_cost_usd": 10.0})
    engine = make_engine(config)
    state = engine.setup(wait=False)

    class _Weird:
        def ping(self):
            return True

        def try_state(self):
            return True  # not a dict

        def identify(self, *a, **k):
            return {"ok": True}

    monkeypatch.setattr(engine, "beacon", lambda _s: _Weird())

    result = engine.sync_watchdog_policy(state)

    assert result["reachable"] is False and result["changed"] == {}


# -- gpu eta: non-blocking boot progress -------------------------------------


class _SilentWatchdog:
    """A watchdog endpoint that does not answer yet (box up, server not up)."""

    def ping(self):
        return False

    def try_state(self):
        return None

    def fetch_status(self):
        return None

    def events(self, limit=100):
        return []


class _FetchingWatchdog(_SilentWatchdog):
    """Reachable watchdog whose weight fetch is in flight."""

    def try_state(self):
        return {"starting": True, "runtime_alive": True, "terminated": False}

    def fetch_status(self):
        return {"state": "fetching", "bytes_total": 1}


def _probe(monkeypatch, ok: bool):
    monkeypatch.setattr(
        "gpu4agents.core.engine.health_probe", lambda _url, timeout=3.0: (ok, "stub")
    )


def _set_endpoint(engine, url="http://gpu.test:8000"):
    with engine.store.process_lock():
        s = engine.store.load()
        s.endpoint = url
        engine.store.save(s)


def test_eta_flags_an_overdue_boot_and_suggests_another_offer(engine, monkeypatch):
    # A boot that passes its estimate must not sit at "99%, 0s left" forever
    # with no actionable next step: flag it overdue, and past ~2x suggest
    # destroying and trying another offer (a slow host is the usual cause).
    import time as _time

    engine.setup(wait=False)
    with engine.store.process_lock():
        s = engine.store.load()
        s.boot_started_at = _time.time() - 1300  # past 2x the 600s default estimate
        engine.store.save(s)
    monkeypatch.setattr(engine, "beacon", lambda _s: _SilentWatchdog())

    out = engine.eta()
    assert out["phase"] in ("provisioning", "booting", "downloading_weights", "loading_model")
    assert out["ready"] is False
    assert out["overdue"] is True
    assert out["eta_s"] == 0.0 and out["progress"] == 0.99
    assert "destroy" in out["next"].lower() and "offer" in out["next"].lower()


def test_eta_is_not_overdue_before_the_estimate(engine, monkeypatch):
    import time as _time

    engine.setup(wait=False)
    with engine.store.process_lock():
        s = engine.store.load()
        s.boot_started_at = _time.time() - 60  # well under the 600s estimate
        engine.store.save(s)
    monkeypatch.setattr(engine, "beacon", lambda _s: _SilentWatchdog())

    out = engine.eta()
    assert out["overdue"] is False and out["eta_s"] > 0.0


def test_eta_next_for_early_phases_does_not_point_at_logs_that_fail_yet(engine, monkeypatch):
    # Before the watchdog answers there is no container and no onstart log to
    # read, so the `next` must not send the user to `gpu logs` (it errors).
    engine.setup(wait=False)
    monkeypatch.setattr(engine, "beacon", lambda _s: _SilentWatchdog())
    out = engine.eta()
    assert out["phase"] in ("provisioning", "booting")
    assert "gpu logs" not in out["next"], out["next"]
    assert "gpu eta" in out["next"] or "gpu wait" in out["next"]


def test_eta_reports_none_without_an_instance(engine):
    out = engine.eta()
    assert out["phase"] == "none"
    assert out["ready"] is False and out["failed"] is False
    assert out["instance_id"] is None and out["eta_s"] is None
    assert out["next"] and "gpu setup" in out["next"]


def test_eta_reports_ready_only_when_the_health_probe_passes(engine, monkeypatch):
    state = engine.setup(wait=False)
    _set_endpoint(engine)
    watchdog = _RecordingWatchdog(engine.policy_config(state.hourly_cost_usd).to_dict())
    monkeypatch.setattr(engine, "beacon", lambda _s: watchdog)

    # The launcher is up (watchdog says runtime_alive) but the server is not
    # answering yet: that is loading, NOT ready.
    _probe(monkeypatch, False)
    loading = engine.eta()
    assert loading["ready"] is False and loading["phase"] in ("loading_model", "downloading_weights")

    # The server answers its health URL: ready.
    _probe(monkeypatch, True)
    out = engine.eta()
    assert out["phase"] == "ready"
    assert out["ready"] is True and out["failed"] is False
    assert out["eta_s"] is None and out["elapsed_s"] is None and out["progress"] == 1.0


def test_eta_reports_ready_with_the_watchdog_disabled(engine, monkeypatch):
    """No watchdog at all: readiness still comes from the health probe."""
    engine.setup(wait=False)
    _set_endpoint(engine)
    monkeypatch.setattr(engine, "beacon", lambda _s: None)
    _probe(monkeypatch, True)

    out = engine.eta()
    assert out["phase"] == "ready" and out["ready"] is True


def test_eta_reports_downloading_when_the_fetch_is_in_flight(engine, monkeypatch):
    engine.setup(wait=False)
    _set_endpoint(engine)
    monkeypatch.setattr(engine, "beacon", lambda _s: _FetchingWatchdog())
    _probe(monkeypatch, False)

    out = engine.eta()
    assert out["phase"] == "downloading_weights"
    assert out["ready"] is False and out["failed"] is False


def test_eta_estimates_the_total_from_history_for_this_model(engine, monkeypatch):
    state = engine.setup(wait=False)
    _set_endpoint(engine)
    engine._boot_history().record(400.0, gpu="H200", model=engine.config.model.id, kind="cold")
    engine._boot_history().record(9.0, gpu="H200", model="some/other-model", kind="restart")
    engine.provider.instances[state.instance_id].state = InstanceState.READY
    monkeypatch.setattr(engine, "beacon", lambda _s: _SilentWatchdog())
    _probe(monkeypatch, False)

    out = engine.eta()

    assert out["phase"] == "booting"
    assert out["estimated_total_s"] == 400.0  # the other model's 9s is excluded
    assert out["eta_s"] is not None and 0.0 < out["eta_s"] <= 400.0
    assert 0.0 <= out["progress"] < 1.0


def test_eta_reports_a_failed_boot_with_a_reason(engine, monkeypatch):
    engine.setup(wait=False)
    _set_endpoint(engine)
    monkeypatch.setattr(engine, "beacon", lambda _s: _DeadRuntimeWatchdog())
    _probe(monkeypatch, False)

    out = engine.eta()

    assert out["phase"] == "failed"
    assert out["failed"] is True and out["ready"] is False
    assert out["eta_s"] is None and out["elapsed_s"] is None
    assert "model server process exited" in out["reason"]


def test_eta_surfaces_a_cleaned_up_setup_failure(engine):
    """A setup that failed and destroyed its instance leaves a reason, not a
    bare 'no machine' that invites a blind re-rent."""
    with engine.store.process_lock():
        s = engine.store.load()
        s.last_setup_error = "every host failed to boot"
        engine.store.save(s)

    out = engine.eta()
    assert out["phase"] == "failed" and out["failed"] is True
    assert "every host failed" in out["reason"]


def test_eta_reports_a_stopped_machine_as_stopped_even_if_the_old_ip_answers(engine, monkeypatch):
    # A stopped machine keeps its old endpoint; that ip:port may now serve
    # another tenant and return 200. eta must NOT probe it and call it ready.
    state = engine.setup(wait=False)
    _set_endpoint(engine)
    engine.provider.instances[state.instance_id].state = InstanceState.STOPPED
    monkeypatch.setattr(engine, "beacon", lambda _s: _SilentWatchdog())
    _probe(monkeypatch, True)  # the stale address answers - must be ignored

    out = engine.eta()
    assert out["phase"] == "stopped"
    assert out["ready"] is False and out["failed"] is False
    assert out["elapsed_s"] is None  # no stale created_at age for an off-ladder phase
    assert out["next"] and "gpu setup" in out["next"]


def test_a_fresh_setup_clears_a_prior_setup_failure(engine):
    with engine.store.process_lock():
        s = engine.store.load()
        s.last_setup_error = "an old failure from before"
        engine.store.save(s)

    engine.setup(wait=False)  # a new provision supersedes the old failure

    assert engine.store.load().last_setup_error is None


def test_setup_persists_the_cleared_failure_even_when_it_then_raises(write_config):
    config = write_config()
    engine = make_engine(config)
    engine.setup(wait=False)
    with engine.store.process_lock():
        s = engine.store.load()
        s.last_setup_error = "an old failure from before"
        engine.store.save(s)

    changed = write_config(model={"id": "org/some-other-model"})
    other = make_engine(changed)
    other.provider.instances = engine.provider.instances
    with pytest.raises(ConfigError):  # fingerprint mismatch, raised after the clear
        other.setup(wait=False)

    # The clear must have been persisted before the raise, so eta does not keep
    # reporting a failure the user has moved past.
    assert other.store.load().last_setup_error is None


def test_destroy_clears_a_stale_setup_failure_when_nothing_is_provisioned(engine):
    with engine.store.process_lock():
        s = engine.store.load()
        s.last_setup_error = "a setup that failed and was cleaned up"
        engine.store.save(s)

    result = engine.destroy()

    assert result["changed"] is False
    assert engine.store.load().last_setup_error is None


def test_no_wait_is_refused_for_a_client_deployed_runtime(write_config):
    # An hf/custom primary (and any secondary service) is deployed during setup,
    # not by a launcher on the box, so --no-wait would leave it idle and billing.
    engine = make_engine(write_config(runtime={"engine": "hf"}))
    with pytest.raises(ConfigError) as exc:
        engine.setup(wait=False)
    assert "--no-wait" in str(exc.value)
    assert engine.provider.counter == 0  # refused before anything was rented


def test_a_restart_clears_the_stale_endpoint_before_waiting(write_config, monkeypatch):
    """During a restart the saved state must not keep the old endpoint, or a
    concurrent `gpu eta` probes a dead/reassigned address."""
    engine, _, _ = _booting(write_config, monkeypatch)
    state = engine.setup()  # cold boot to ready
    endpoints = []
    real_wait_running = engine._wait_running

    def _spy(s, *a, **k):
        endpoints.append(s.endpoint)  # what a concurrent eta would see now
        return real_wait_running(s, *a, **k)

    monkeypatch.setattr(engine, "_wait_running", _spy)
    engine.provider.instances[state.instance_id].state = InstanceState.STOPPED

    engine.setup()  # restart

    assert endpoints and endpoints[-1] is None, "the stale endpoint was cleared before the wait"


def test_eta_reports_ready_for_a_healthy_services_machine_after_reconcile(write_config, monkeypatch):
    # Regression: `eta` reconciles first, and derive_state turns a running
    # machine into IDLE (or BUSY with workloads). A services machine is ready on
    # its saved serving state, so readiness must not demand the literal "ready"
    # string, or `gpu wait` hangs forever on every services machine.
    plain = make_engine(write_config())
    plain.setup(wait=False)
    with plain.store.process_lock():  # a finished boot: serving, startup grace over
        s = plain.store.load()
        s.endpoint = "http://gpu.test:8000"
        s.starting = False
        s.state = InstanceState.READY.value
        s.boot_started_at = None  # ensure_ready finished and cleared it
        plain.store.save(s)

    svc = make_engine(write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC]))
    svc.provider.instances = plain.provider.instances  # same machine, services config
    monkeypatch.setattr(svc, "beacon", lambda _s: _SilentWatchdog())
    _probe(monkeypatch, True)

    out = svc.eta()
    assert out["state"] != "starting" and out["state"] != "ready", (
        "reconcile should have demoted the running machine to a serving state (idle/busy)"
    )
    assert out["ready"] is True and out["phase"] == "ready"


def test_eta_withholds_ready_when_a_services_boot_never_finished(write_config, monkeypatch):
    # The watchdog clears `starting` when the primary answers, even if a
    # secondary never came up. A boot still in progress (boot_started_at set)
    # must not read ready just because the primary probes healthy.
    plain = make_engine(write_config())
    plain.setup(wait=False)
    with plain.store.process_lock():
        s = plain.store.load()
        s.endpoint = "http://gpu.test:8000"
        s.starting = False  # primary answered, watchdog cleared it
        s.state = InstanceState.READY.value
        s.boot_started_at = 1.0  # but ensure_ready never finished (secondary failed)
        plain.store.save(s)

    svc = make_engine(write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC]))
    svc.provider.instances = plain.provider.instances
    monkeypatch.setattr(svc, "beacon", lambda _s: _SilentWatchdog())
    _probe(monkeypatch, True)

    out = svc.eta()
    assert out["ready"] is False, "a services machine whose boot never finished is not ready"


def test_no_wait_recreate_refuses_before_destroying_the_old_machine(write_config):
    # The --no-wait guard must fire before the recreate terminate, or the user
    # loses a running machine and then gets a ConfigError.
    plain = make_engine(write_config())
    first = plain.setup(wait=False)

    svc = make_engine(write_config(runtime={"gpu_memory_utilization": 0.7}, services=[_HF_SVC]))
    svc.provider.instances = plain.provider.instances
    with pytest.raises(ConfigError) as exc:
        svc.setup(recreate=True, wait=False)
    assert "--no-wait" in str(exc.value)
    assert ("destroy", first.instance_id) not in svc.provider.calls
    assert first.instance_id in svc.provider.instances, "the old machine was destroyed before the refusal"


def test_wake_for_outputs_restores_stopped_when_the_restart_fails(write_config, monkeypatch):
    # A failed wake must leave the state STOPPED, not a phantom STARTING that a
    # later idle check reads as a running machine and destroys with its results.
    engine = make_engine(write_config())
    engine.setup(wait=False)
    engine.stop()

    def _boom(_instance):
        raise ProviderError("start failed")

    monkeypatch.setattr(engine.provider, "start", _boom)
    with pytest.raises(ProviderError):
        engine._wake_for_outputs(engine.store.load())

    saved = engine.store.load()
    assert saved.state == InstanceState.STOPPED.value
    assert saved.boot_started_at is None and saved.boot_kind is None


def test_a_failed_restart_restores_the_stopped_state(write_config, monkeypatch):
    engine = make_engine(write_config())
    state = engine.setup(wait=False)
    engine.stop()
    engine.provider.instances[state.instance_id].state = InstanceState.STOPPED

    def _boom(_instance):
        raise ProviderError("start failed")

    monkeypatch.setattr(engine.provider, "start", _boom)
    with pytest.raises(ProviderError):
        engine.ensure_ready()

    saved = engine.store.load()
    assert saved.state == InstanceState.STOPPED.value
    assert saved.starting is False and saved.boot_started_at is None


def test_eta_reads_the_last_state_while_a_setup_holds_the_lock(engine, monkeypatch):
    """The point of `gpu eta` is to poll during a setup; it must not deadlock or
    crash on the process lock that setup holds, like `gpu status` does not."""
    from gpu4agents.core.errors import LockBusy

    state = engine.setup(wait=False)
    _set_endpoint(engine)
    watchdog = _RecordingWatchdog(engine.policy_config(state.hourly_cost_usd).to_dict())
    monkeypatch.setattr(engine, "beacon", lambda _s: watchdog)
    _probe(monkeypatch, True)

    def _busy(*_a, **_k):
        raise LockBusy("a setup holds the lock")

    monkeypatch.setattr(engine.store, "process_lock", _busy)

    out = engine.eta()  # the watchdog and probe need no lock
    assert out["phase"] == "ready" and out["ready"] is True


def test_a_real_boot_is_recorded_once_for_the_eta_history(write_config, monkeypatch):
    import json

    engine, _, _ = _booting(write_config, monkeypatch)
    engine.setup()  # a real first boot, through to ready
    history = engine.store.dir / "boot_history.json"
    assert history.is_file()
    assert len(json.loads(history.read_text())) == 1, "the boot was recorded once"

    engine.setup()  # reuse of an already-serving machine: not a boot
    assert len(json.loads(history.read_text())) == 1, "a no-op reuse records nothing"
