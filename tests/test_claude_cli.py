"""`gpu claude`: wire Claude Code to the gateway from gpu.yaml (turnkey)."""

from __future__ import annotations

import pytest

from gpu4agents.cli.claude import claude_env
from gpu4agents.core.config import RuntimeConfig

from conftest import BASE_CONFIG


def _cfg(**over):
    body = dict(BASE_CONFIG)
    body.update(over)
    return RuntimeConfig.model_validate(body)


def test_claude_env_from_gpu_yaml():
    cfg = _cfg(
        gateway={"enabled": True, "adapter": "anthropic-openai"},
        runtime={"engine": "llama", "quant": "Q5_K_XL", "context_length": 262144},
        model={"id": "peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF"},
    )
    env = claude_env(cfg)
    # one per-user daemon on the default port; this project is the /<slug> route
    assert env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:18090/")
    assert env["ANTHROPIC_BASE_URL"].rstrip("/") != "http://127.0.0.1:18090"
    assert env["ANTHROPIC_MODEL"] == "peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF"
    # Claude Code needs every model alias set to the same served model
    for k in ("ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
              "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL"):
        assert env[k] == "peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF"
    # context window from gpu.yaml, so Claude Code doesn't assume 1M for an unknown id
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "262144"
    assert int(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"]) <= 32000


def test_claude_env_uses_served_name_when_set():
    cfg = _cfg(
        gateway={"enabled": True, "adapter": "anthropic-openai"},
        model={"id": "org/Big-Model", "served_name": "cyber"},
    )
    env = claude_env(cfg)
    assert env["ANTHROPIC_MODEL"] == "cyber"
    # the daemon's /<slug> route, not a per-project port
    assert env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:18090/")


def test_starting_gateway_line_goes_to_stderr_not_stdout(monkeypatch):
    # `gpu claude -p --output-format stream-json` pipes stdout; any line gpu
    # writes there before the exec corrupts the JSON stream. It must use stderr.
    from gpu4agents.cli import claude as cc
    from gpu4agents.cli import _common  # the shared stdout/stderr Consoles cc uses

    out, err = [], []
    monkeypatch.setattr(_common.console, "print", lambda *a, **k: out.append(" ".join(str(x) for x in a)))
    monkeypatch.setattr(_common.err_console, "print", lambda *a, **k: err.append(" ".join(str(x) for x in a)))
    seq = iter([None, "multiplex"])  # nothing there, then the multiplexer after we start it
    monkeypatch.setattr(cc, "_gateway_kind", lambda h, p: next(seq))
    monkeypatch.setattr(cc.subprocess, "Popen", lambda *a, **k: None)
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/gpu")

    class _Ctx:
        def config(self):
            class _C:
                project_dir = "/tmp/x"

            return _C()

    cc._ensure_gateway(_Ctx(), "127.0.0.1", 18090)
    assert any("starting gateway" in m for m in err)
    assert not any("starting gateway" in m for m in out)


def test_ensure_gateway_refuses_foreign_single_daemon(monkeypatch):
    # A pre-0.21 single-project daemon holds the port and is not ours: refuse,
    # don't start a child, don't route blind to another project's machine.
    import typer
    from gpu4agents.cli import claude as cc

    monkeypatch.setattr(cc, "_gateway_kind", lambda h, p: "single")
    monkeypatch.setattr(cc.gw_process, "running_pid", lambda: None)  # not our daemon
    popped = []
    monkeypatch.setattr(cc.subprocess, "Popen", lambda *a, **k: popped.append(a))

    class _Ctx:
        def config(self):
            class _C:
                project_dir = "/tmp/x"

            return _C()

    with pytest.raises(typer.Exit) as ei:
        cc._ensure_gateway(_Ctx(), "127.0.0.1", 18090)
    assert ei.value.exit_code == 12
    assert not popped  # refused without starting anything


def test_ensure_gateway_restarts_own_stale_single_daemon(monkeypatch):
    # The stale single-project daemon on the port is ours (our pidfile is live):
    # stop it, then start the multiplexer.
    from gpu4agents.cli import claude as cc

    seq = iter(["single", "multiplex"])
    monkeypatch.setattr(cc, "_gateway_kind", lambda h, p: next(seq))
    monkeypatch.setattr(cc.gw_process, "running_pid", lambda: 4321)  # ours, alive
    monkeypatch.setattr(cc.gw_process, "pid_is_gateway", lambda pid: True)  # confirmed ours
    stopped, popped = [], []
    monkeypatch.setattr(cc.gw_process, "stop_gateway", lambda **k: stopped.append(True))
    monkeypatch.setattr(cc.subprocess, "Popen", lambda *a, **k: popped.append(True))

    class _Ctx:
        def config(self):
            class _C:
                project_dir = "/tmp/x"

            return _C()

    cc._ensure_gateway(_Ctx(), "127.0.0.1", 18090)
    assert stopped == [True]  # stopped our stale single daemon
    assert popped == [True]   # and started the multiplexer


def test_ensure_gateway_refuses_when_stale_pid_is_not_our_gateway(monkeypatch):
    # The pidfile pid is alive but the OS reused it for an unrelated process
    # (its cmdline is not a gpu gateway). We must NOT kill it: refuse instead.
    import typer
    from gpu4agents.cli import claude as cc

    monkeypatch.setattr(cc, "_gateway_kind", lambda h, p: "single")
    monkeypatch.setattr(cc.gw_process, "running_pid", lambda: 9999)   # alive...
    monkeypatch.setattr(cc.gw_process, "pid_is_gateway", lambda pid: False)  # ...but not ours
    stopped, popped = [], []
    monkeypatch.setattr(cc.gw_process, "stop_gateway", lambda **k: stopped.append(True))
    monkeypatch.setattr(cc.subprocess, "Popen", lambda *a, **k: popped.append(True))

    class _Ctx:
        def config(self):
            class _C:
                project_dir = "/tmp/x"

            return _C()

    with pytest.raises(typer.Exit) as ei:
        cc._ensure_gateway(_Ctx(), "127.0.0.1", 18090)
    assert ei.value.exit_code == 12
    assert stopped == []  # never killed the unrelated process
    assert popped == []


def test_adapter_mismatch_warning_goes_to_stderr(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from gpu4agents.cli import claude as cc
    from gpu4agents.cli import _common
    from gpu4agents.cli.main import app

    monkeypatch.chdir(tmp_path)
    assert CliRunner().invoke(app, ["init", "--model", "org/m", "--engine", "vllm", "--claude"]).exit_code == 0
    # Break the adapter so the warning fires, and prove it never reaches stdout.
    gpu_yaml = tmp_path / "gpu.yaml"
    gpu_yaml.write_text(gpu_yaml.read_text().replace("adapter: anthropic-openai", "adapter: openai"))
    out, err = [], []
    monkeypatch.setattr(_common.console, "print", lambda *a, **k: out.append(" ".join(str(x) for x in a)))
    monkeypatch.setattr(_common.err_console, "print", lambda *a, **k: err.append(" ".join(str(x) for x in a)))
    monkeypatch.setattr(cc, "_ensure_gateway", lambda *a: None)
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/claude")
    monkeypatch.setattr(cc.os, "execve", lambda path, argv, env: None)
    result = CliRunner().invoke(app, ["claude"])
    assert result.exit_code == 0
    assert any("adapter" in m for m in err)        # the warning went to stderr
    assert not any("adapter" in m for m in out)    # and stayed off stdout


def test_scrub_removes_provider_keys_and_profile_variants():
    from gpu4agents.core.provider_keys import scrub_provider_keys

    env = {
        "VAST_API_KEY": "v", "VAST_API_KEY__staging": "v2",
        "RUNPOD_API_KEY": "r", "LAMBDA_API_KEY": "l",
        "PATH": "/bin", "HF_TOKEN": "hf", "ANTHROPIC_AUTH_TOKEN": "x",
    }
    out = scrub_provider_keys(env)
    assert "VAST_API_KEY" not in out
    assert "VAST_API_KEY__staging" not in out       # profile variant gone too
    assert "RUNPOD_API_KEY" not in out
    assert "LAMBDA_API_KEY" not in out
    assert out["PATH"] == "/bin"                     # non-provider env kept
    assert out["HF_TOKEN"] == "hf"
    assert out["ANTHROPIC_AUTH_TOKEN"] == "x"


def test_claude_exec_env_has_no_provider_key(tmp_path, monkeypatch):
    # The provider key must never reach the claude child; it does no provider work.
    from typer.testing import CliRunner
    from gpu4agents.cli import claude as cc
    from gpu4agents.cli.main import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VAST_API_KEY", "SECRET")
    assert CliRunner().invoke(app, ["init", "--model", "org/m", "--engine", "vllm", "--claude"]).exit_code == 0
    seen = {}
    monkeypatch.setattr(cc, "_ensure_gateway", lambda *a: None)
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/claude")
    monkeypatch.setattr(cc.os, "execve", lambda path, argv, env: seen.update(env=env))
    result = CliRunner().invoke(app, ["claude"])
    assert result.exit_code == 0, result.stdout
    assert "VAST_API_KEY" not in seen["env"]
    assert seen["env"]["ANTHROPIC_AUTH_TOKEN"]  # placeholder still set


def test_gpu_claude_passes_claude_options_through(tmp_path, monkeypatch):
    # `gpu claude -p "..." --permission-mode acceptEdits` must reach claude untouched.
    from typer.testing import CliRunner
    from gpu4agents.cli import claude as cc
    from gpu4agents.cli.main import app

    monkeypatch.chdir(tmp_path)
    assert CliRunner().invoke(app, ["init", "--model", "org/m", "--engine", "vllm", "--claude"]).exit_code == 0
    seen = {}
    monkeypatch.setattr(cc, "_ensure_gateway", lambda *a: None)
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/claude")
    monkeypatch.setattr(cc.os, "execve", lambda path, argv, env: seen.update(argv=argv, env=env))
    result = CliRunner().invoke(app, ["claude", "-p", "hi", "--permission-mode", "acceptEdits"])
    assert result.exit_code == 0, result.stdout
    assert seen["argv"] == ["/bin/claude", "-p", "hi", "--permission-mode", "acceptEdits"]
    assert seen["env"]["ANTHROPIC_AUTH_TOKEN"]
