"""`gpu status` drift detection: the two policy blocks must not disagree silently."""

from __future__ import annotations

from gpu4agents.cli.status import policy_drift


def test_policy_drift_lists_fields_that_disagree():
    payload = {
        "policy": {"max_session_cost_usd": 10.0, "idle_timeout_s": 900.0},
        "watchdog": {
            "remote_state": {
                "policy": {"max_session_cost_usd": 5.0, "idle_timeout_s": 900.0}
            }
        },
    }
    assert policy_drift(payload) == [("max_session_cost_usd", 10.0, 5.0)]


def test_no_drift_when_the_watchdog_is_unreachable():
    payload = {
        "policy": {"max_session_cost_usd": 10.0},
        "watchdog": {"remote_state": None},
    }
    assert policy_drift(payload) == []


def test_no_drift_when_the_two_policies_agree():
    payload = {
        "policy": {"max_session_cost_usd": 5.0},
        "watchdog": {"remote_state": {"policy": {"max_session_cost_usd": 5.0}}},
    }
    assert policy_drift(payload) == []
