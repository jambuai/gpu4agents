"""Embedded role prompts and `gpu spawn-claude --role` / `gpu agent role`."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from gpu4agents.cli.main import app


def test_orchestrator_role_ships_and_names_the_delegation_command():
    from gpu4agents.agent.role_prompts import role_names, role_prompt

    assert "orchestrator" in role_names()
    text = role_prompt("orchestrator")
    # It is the orchestrator doctrine, and it points at the real dispatch command.
    assert "Mission Orchestrator" in text
    assert "gpu spawn-claude" in text
    assert "acceptEdits" in text  # tells it how to let an executor edit files


def test_unknown_role_is_a_clear_error_not_a_crash():
    from gpu4agents.agent.role_prompts import role_prompt
    from gpu4agents.core.errors import ConfigError

    with pytest.raises(ConfigError) as ei:
        role_prompt("nope")
    assert "unknown role" in str(ei.value) and "orchestrator" in str(ei.value)


def test_role_prompt_refuses_a_path_traversal_name():
    # `../skill/SKILL` must not load an arbitrary .md as the system prompt.
    from gpu4agents.agent.role_prompts import role_prompt
    from gpu4agents.core.errors import ConfigError

    with pytest.raises(ConfigError):
        role_prompt("../skill/SKILL")


def test_spawn_claude_rejects_an_empty_role_instead_of_a_silent_paid_run(monkeypatch):
    # `--role ""` (an unset $ROLE) must error, not launch a paid run with no doctrine.
    from gpu4agents.cli import claude as cc

    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-key")
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/claude")
    ran = {"called": False}
    monkeypatch.setattr(
        cc.subprocess, "run",
        lambda argv, **kw: ran.update(called=True) or SimpleNamespace(returncode=0),
    )
    result = CliRunner().invoke(app, ["spawn-claude", "task", "--role", ""])
    assert result.exit_code != 0
    assert not ran["called"]


def test_agent_role_prints_the_orchestrator_prompt():
    result = CliRunner().invoke(app, ["agent", "role", "orchestrator"])
    assert result.exit_code == 0, result.output
    assert "Mission Orchestrator" in result.output
    assert "gpu spawn-claude" in result.output


def test_agent_role_rejects_an_unknown_role():
    result = CliRunner().invoke(app, ["agent", "role", "nope"])
    assert result.exit_code != 0
    assert "Traceback" not in result.output


def test_spawn_claude_role_injects_the_doctrine_as_append_system_prompt(monkeypatch):
    from gpu4agents.cli import claude as cc
    from gpu4agents.agent.role_prompts import role_prompt

    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-key")
    captured = {}
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/claude")
    monkeypatch.setattr(
        cc.subprocess, "run",
        lambda argv, **kw: captured.update(argv=argv) or SimpleNamespace(returncode=0),
    )
    result = CliRunner().invoke(
        app, ["spawn-claude", "run the mission", "--role", "orchestrator",
              "--permission-mode", "acceptEdits"]
    )
    assert result.exit_code == 0, result.output
    argv = captured["argv"]
    assert "--append-system-prompt" in argv
    injected = argv[argv.index("--append-system-prompt") + 1]
    assert injected.startswith(role_prompt("orchestrator"))  # the doctrine, plus a runtime footer
    assert "Your environment" in injected and "spawn-claude" in injected  # resolved binary + caps
    # It can dispatch, and its spend is capped.
    assert "--allowedTools" in argv
    assert argv[argv.index("--max-budget-usd") + 1] == "20"
    # The doctrine is a system prompt, not the task: the task is still the prompt.
    assert argv[-2:] == ["--", "run the mission"]


def test_spawn_claude_without_a_role_injects_no_system_prompt(monkeypatch):
    from gpu4agents.cli import claude as cc

    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-key")
    captured = {}
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/claude")
    monkeypatch.setattr(
        cc.subprocess, "run",
        lambda argv, **kw: captured.update(argv=argv) or SimpleNamespace(returncode=0),
    )
    result = CliRunner().invoke(app, ["spawn-claude", "task"])
    assert result.exit_code == 0, result.output
    assert "--append-system-prompt" not in captured["argv"]


def test_spawn_claude_rejects_an_unknown_role(monkeypatch):
    from gpu4agents.cli import claude as cc

    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-key")
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/claude")
    ran = {"called": False}
    monkeypatch.setattr(
        cc.subprocess, "run",
        lambda argv, **kw: ran.update(called=True) or SimpleNamespace(returncode=0),
    )
    result = CliRunner().invoke(app, ["spawn-claude", "task", "--role", "nope"])
    assert result.exit_code != 0
    assert not ran["called"]  # refused before launching claude


# --- orchestration guardrails (depth, mission counter, budget) ---

def _spawn(monkeypatch, args):
    """Invoke spawn-claude with subprocess.run stubbed; return (result, argv, env)."""
    from gpu4agents.cli import claude as cc

    cap = {}
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/claude")
    monkeypatch.setattr(
        cc.subprocess, "run",
        lambda argv, **kw: cap.update(argv=argv, env=kw.get("env")) or SimpleNamespace(returncode=0),
    )
    result = CliRunner().invoke(app, ["spawn-claude", *args])
    return result, cap.get("argv"), cap.get("env")


def test_an_executor_cannot_spawn_beyond_the_depth_cap(monkeypatch):
    from gpu4agents.agent import orchestration as orch

    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-key")
    monkeypatch.setenv(orch.DEPTH_ENV, "2")  # already at the floor's limit
    result, argv, _ = _spawn(monkeypatch, ["task"])
    assert result.exit_code != 0
    assert argv is None  # claude never launched


def test_a_nested_orchestrator_is_refused(monkeypatch):
    from gpu4agents.agent import orchestration as orch

    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-key")
    monkeypatch.setenv(orch.DEPTH_ENV, "1")  # inside a spawned session
    result, argv, _ = _spawn(monkeypatch, ["mission", "--role", "orchestrator"])
    assert result.exit_code != 0
    assert argv is None


def test_a_dispatched_executor_reserves_a_mission_slot_and_descends(monkeypatch):
    from gpu4agents.agent import orchestration as orch

    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-key")
    monkeypatch.setenv(orch.DEPTH_ENV, "1")               # dispatched by an orchestrator
    monkeypatch.setenv(orch.MISSION_ENV, "mission-xyz")
    result, argv, env = _spawn(monkeypatch, ["task", "--permission-mode", "acceptEdits"])
    assert result.exit_code == 0, result.output
    assert env[orch.DEPTH_ENV] == "2"                     # the child is one level deeper
    assert env[orch.MISSION_ENV] == "mission-xyz"         # same mission
    # an equal share of the mission budget, not the whole thing
    assert argv[argv.index("--max-budget-usd") + 1] == f"{orch.EXECUTOR_BUDGET_USD:g}"
    counter = orch.MissionCounter("mission-xyz")
    assert counter._read()["total"] == 1                  # a slot was counted
    assert counter._read()["running"] == 0                # and released when it finished


def test_the_mission_counter_caps_total_and_concurrency():
    from gpu4agents.agent import orchestration as orch
    from gpu4agents.core.errors import ConfigError

    counter = orch.MissionCounter("cap-test")
    for _ in range(orch.MAX_CONCURRENT):
        counter.reserve()
    with pytest.raises(ConfigError):   # a (MAX_CONCURRENT+1)th concurrent slot
        counter.reserve()
    for _ in range(orch.MAX_CONCURRENT):
        counter.release()
    # drive total to the cap
    while counter._read()["total"] < orch.MAX_TOTAL:
        counter.reserve()
        counter.release()
    with pytest.raises(ConfigError):   # total is exhausted
        counter.reserve()


def test_a_dispatched_executor_inherits_the_orchestrators_endpoint(monkeypatch):
    from gpu4agents.agent import orchestration as orch
    import json as _j

    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-key")
    monkeypatch.setenv(orch.DEPTH_ENV, "1")
    monkeypatch.setenv(orch.MISSION_ENV, "m2")
    monkeypatch.setenv(orch.BASE_URL_ENV, "https://corp-gw.example/v1")  # orchestrator's endpoint
    result, argv, env = _spawn(monkeypatch, ["task"])
    assert result.exit_code == 0, result.output
    settings = _j.loads(argv[argv.index("--settings") + 1])
    assert settings["env"]["ANTHROPIC_BASE_URL"] == "https://corp-gw.example/v1"
    assert env[orch.BASE_URL_ENV] == "https://corp-gw.example/v1"  # passed on again
