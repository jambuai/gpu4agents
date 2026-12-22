"""`gpu status` drift detection: the two policy blocks must not disagree silently,
and the drift must be visible in both the human and the JSON (MCP) output."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from gpu4agents.cli.main import app
from gpu4agents.core.engine import Engine

runner = CliRunner()


def _drift_payload() -> dict:
    return {
        "provider": "vast",
        "instance_id": "i-1",
        "state": "ready",
        "model": "org/model",
        "endpoint": None,
        "decision": {"action": "none", "reason": "within_policy", "detail": {}},
        "policy": {"max_session_cost_usd": 10.0},
        "policy_drift": [["max_session_cost_usd", 10.0, 5.0]],
        "policy_drift_fix": "gpu policy sync",
        "watchdog": {"enabled": True, "reachable": True, "url": "http://x"},
        "workloads": [],
    }


def test_status_warns_on_policy_drift(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init", "--model", "org/model"]).exit_code == 0
    monkeypatch.setattr(Engine, "status", lambda self: _drift_payload())

    result = runner.invoke(app, ["status"])

    assert result.exit_code == 0, result.stdout
    assert "POLICY DRIFT" in result.stdout
    assert "max_session_cost_usd" in result.stdout
    assert "gpu policy sync" in result.stdout


def test_status_json_carries_policy_drift_for_agents(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init", "--model", "org/model"]).exit_code == 0
    monkeypatch.setattr(Engine, "status", lambda self: _drift_payload())

    result = runner.invoke(app, ["--json", "status"])

    assert result.exit_code == 0, result.stdout
    data = json.loads(result.stdout)
    assert data["policy_drift"] == [["max_session_cost_usd", 10.0, 5.0]]
