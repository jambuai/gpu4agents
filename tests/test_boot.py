"""Boot phase ladder and history-calibrated ETA (provisioning-eta feedback)."""

from __future__ import annotations

from gpu4agents.core import boot


def phase(**overrides) -> tuple:
    # A plain running-and-serving machine, then override one signal at a time.
    base = dict(
        has_instance=True,
        setup_active=False,
        provider_terminal_failed=False,
        provider_terminal_stopped=False,
        provider_running=True,
        watchdog_reachable=True,
        healthy=True,
        saved_ready=True,
        has_services=False,
        fetching=False,
        runtime_exited=False,
        engine_none=False,
    )
    base.update(overrides)
    return boot.boot_phase(**base)


def test_no_instance_and_no_setup_is_none():
    assert phase(has_instance=False, healthy=None) == ("none", False, False)


def test_no_instance_but_a_setup_is_running_is_provisioning():
    # A background setup searching offers has not created the instance yet.
    assert phase(has_instance=False, setup_active=True, healthy=None) == (
        "provisioning",
        False,
        False,
    )


def test_a_provider_failed_state_is_a_failure():
    assert phase(provider_terminal_failed=True, healthy=False) == ("failed", False, True)


def test_a_dead_server_is_a_failure():
    assert phase(runtime_exited=True, healthy=False) == ("failed", False, True)


def test_a_dead_server_during_an_active_setup_is_not_terminal():
    # Mid-setup a host can die and be retried on another; do not report failed.
    assert phase(runtime_exited=True, setup_active=True, healthy=False) == (
        "loading_model",
        False,
        False,
    )


def test_readiness_comes_from_the_health_probe_not_the_launcher():
    # The launcher is up and weights are still downloading: NOT ready.
    assert phase(healthy=False, fetching=True) == ("downloading_weights", False, False)
    # The launcher is up but the server has not answered yet: NOT ready.
    assert phase(healthy=False, fetching=False) == ("loading_model", False, False)
    # The server answers: ready.
    assert phase(healthy=True) == ("ready", True, False)


def test_a_reachable_watchdog_means_running_even_if_the_saved_state_is_stale():
    # The busy-lock case: no reconcile, so the saved provider state is stale
    # (still "provisioning", or "stopped" on a restart). A watchdog that answers
    # proves the box is up, so the phase is the load phase, never provisioning.
    assert phase(provider_running=False, healthy=False, fetching=True) == (
        "downloading_weights",
        False,
        False,
    )
    assert phase(provider_terminal_stopped=True, setup_active=True, healthy=False) == (
        "loading_model",
        False,
        False,
    )


def test_running_box_without_a_watchdog_is_booting():
    assert phase(watchdog_reachable=False, healthy=False) == ("booting", False, False)


def test_provider_still_making_the_box_is_provisioning():
    assert phase(
        provider_running=False, watchdog_reachable=False, healthy=False
    ) == ("provisioning", False, False)


def test_a_bare_machine_is_ready_once_the_watchdog_answers():
    assert phase(engine_none=True, healthy=None, saved_ready=False) == ("ready", True, False)


def test_a_bare_machine_with_the_watchdog_disabled_is_ready_when_saved_ready():
    # Nothing to probe and no watchdog: the saved READY state is the signal.
    assert phase(
        engine_none=True, healthy=None, watchdog_reachable=False, saved_ready=True
    ) == ("ready", True, False)


def test_a_bare_machine_is_not_ready_while_its_services_still_load():
    # A reachable watchdog alone is not enough when services must come up first.
    assert phase(
        engine_none=True, healthy=None, has_services=True, saved_ready=False
    ) == ("loading_model", False, False)


def test_a_served_model_is_not_ready_while_its_secondary_services_still_load():
    # The primary answers, but services deploy during setup; the saved READY
    # state (startup grace over) is what proves they are up.
    assert phase(healthy=True, has_services=True, saved_ready=False) == (
        "loading_model",
        False,
        False,
    )


def test_a_served_model_with_services_is_ready_once_the_saved_state_says_so():
    assert phase(healthy=True, has_services=True, saved_ready=True) == ("ready", True, False)


def test_a_stopped_machine_nobody_is_booting_is_stopped():
    assert phase(
        provider_terminal_stopped=True, watchdog_reachable=False, healthy=False
    ) == ("stopped", False, False)


def test_a_disabled_watchdog_still_reaches_ready_through_the_probe():
    # No watchdog at all, but the server answers its health URL.
    assert phase(watchdog_reachable=False, healthy=True) == ("ready", True, False)


# -- history -----------------------------------------------------------------


def test_boot_history_estimate_is_none_when_empty(tmp_path):
    assert boot.BootHistory(tmp_path).estimate() is None


def test_boot_history_estimate_is_the_median_of_past_boots(tmp_path):
    hist = boot.BootHistory(tmp_path)
    for seconds in (300.0, 600.0, 900.0):
        hist.record(seconds, gpu="H200", model="org/m", kind="cold")
    assert hist.estimate() == 600.0


def test_boot_history_filters_the_estimate_by_model(tmp_path):
    hist = boot.BootHistory(tmp_path)
    hist.record(60.0, gpu="H200", model="org/small", kind="cold")
    hist.record(600.0, gpu="H200", model="org/big", kind="cold")
    hist.record(620.0, gpu="H200", model="org/big", kind="cold")
    # Only org/big boots feed its estimate, not the unrelated small model.
    assert hist.estimate(model="org/big") == 610.0


def test_boot_history_filters_the_estimate_by_kind(tmp_path):
    hist = boot.BootHistory(tmp_path)
    hist.record(600.0, gpu="H200", model="org/m", kind="cold")
    hist.record(620.0, gpu="H200", model="org/m", kind="cold")
    hist.record(55.0, gpu="H200", model="org/m", kind="restart")
    # A cold-boot estimate must not be dragged down by one-minute restarts.
    assert hist.estimate(model="org/m", kind="cold") == 610.0
    assert hist.estimate(model="org/m", kind="restart") == 55.0


def test_boot_history_returns_none_for_a_kind_it_has_never_seen(tmp_path):
    hist = boot.BootHistory(tmp_path)
    hist.record(600.0, gpu="H200", model="org/m", kind="cold")
    # The first restart has no restart history; the caller must fall back to the
    # restart default, not borrow the 600s cold boot.
    assert hist.estimate(model="org/m", kind="restart") is None


def test_boot_history_falls_back_to_all_when_the_model_is_new(tmp_path):
    hist = boot.BootHistory(tmp_path)
    hist.record(300.0, gpu="H200", model="org/seen", kind="cold")
    assert hist.estimate(model="org/never-booted") == 300.0


def test_boot_history_keeps_only_the_recent_boots(tmp_path):
    hist = boot.BootHistory(tmp_path, keep=3)
    for seconds in (100.0, 100.0, 100.0, 900.0, 900.0):
        hist.record(seconds, gpu="H200", model="org/m", kind="cold")
    assert hist.estimate() == 900.0


def test_boot_history_ignores_malformed_entries(tmp_path):
    # A file written by a different version, or corrupted, must not crash eta.
    (tmp_path / "boot_history.json").write_text('[1, {"seconds": null}, {"seconds": -4}, "x"]')
    assert boot.BootHistory(tmp_path).estimate() is None


def test_boot_history_survives_a_non_list_file(tmp_path):
    (tmp_path / "boot_history.json").write_text('{"seconds": 5}')
    assert boot.BootHistory(tmp_path).estimate() is None
