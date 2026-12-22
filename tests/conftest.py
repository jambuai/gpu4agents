from __future__ import annotations

import os
import sys
from pathlib import Path

# The watchdog prints every event to stdout for the machine's console log. In
# tests it runs in-process and the events are already asserted from EVENTS_PATH,
# so the console copy is pure noise - and a background watchdog thread can print
# it after pytest's capture has closed, leaking to the terminal. Silence it.
os.environ["JAMBU_WATCHDOG_NO_STDOUT"] = "1"

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpu4agents.core.config import RuntimeConfig, load_config  # noqa: E402

BASE_CONFIG = {
    "version": 1,
    "provider": {"name": "vast"},
    "compute": {"gpu": {"min_vram_gb": 24, "count": 1}, "disk_gb": 80},
    "model": {"id": "empero-ai/Qwythos-9B-v2"},
    "runtime": {"engine": "vllm", "port": 8000, "context_length": 16384},
    "lifecycle": {
        "max_lifetime": "6h",
        "idle_timeout": "15m",
        "auto_stop": True,
        "auto_destroy": False,
        "watchdog": {"enabled": True, "port": 8777, "interval": "60s"},
    },
    "health": {"interval": "60s", "startup_timeout": "10m"},
}


@pytest.fixture(autouse=True)
def jambu_home(tmp_path, monkeypatch):
    """Keep the project registry and sweep state out of the real ~/.gpu."""
    home = tmp_path / "gpu-home"
    monkeypatch.setenv("GPU_HOME", str(home))
    monkeypatch.delenv("JAMBU_HOME", raising=False)
    # `gpu init --model X` reads X's model card; tests that want it unset this.
    monkeypatch.setenv("GPU_NO_MODEL_CARD", "1")
    # pytest's tmp_path is under /tmp, where `gpu init` refuses a project.
    monkeypatch.setenv("GPU_ALLOW_TEMP_PROJECT", "1")
    # The bandwidth floor reads the model's size from the Hub; tests stay offline.
    from gpu4agents.core.engine import Engine

    monkeypatch.setattr(Engine, "weights_bytes", lambda self: None)
    return home


def _deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


@pytest.fixture
def write_config(tmp_path: Path):
    """Writes the primary, namespaced gpu.yaml shape by default.

    Use write_flat_config for the legacy config.yml (no gpu_runtime: wrapper)
    shape specifically.
    """

    def _write(**overrides) -> RuntimeConfig:
        data = _deep_merge(BASE_CONFIG, overrides)
        path = tmp_path / "gpu.yaml"
        path.write_text(yaml.safe_dump({"gpu_runtime": data}, sort_keys=False))
        return load_config(path)

    return _write


@pytest.fixture
def write_flat_config(tmp_path: Path):
    """Writes the legacy, unnamespaced config.yml shape."""

    def _write(**overrides) -> RuntimeConfig:
        data = _deep_merge(BASE_CONFIG, overrides)
        path = tmp_path / "config.yml"
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        return load_config(path)

    return _write


@pytest.fixture
def config(write_config) -> RuntimeConfig:
    return write_config()


@pytest.fixture
def runner(tmp_path):
    """A live watchdog with the job runner loaded, and a client for it."""
    from test_watchdog import Agent, policy

    from gpu4agents.core.job import JobClient

    made: list = []

    def _make(pol=None, **kwargs):
        directory = tmp_path / f"agent{len(made)}"
        directory.mkdir()
        env = {
            "JAMBU_WATCHDOG_EXT": str(directory / "ext"),
            "JAMBU_JOBS_DIR": str(directory / "jobs"),
            "JAMBU_JOB_HEARTBEAT_S": "0.3",
            "JAMBU_JOB_CANCEL_GRACE_S": "1",
        }
        env.update(kwargs.pop("env", {}))
        agent = Agent(directory, pol or policy(idle_timeout_s=600.0), env=env, **kwargs)
        made.append(agent)
        client = JobClient(agent.client)
        client.ensure_runner()
        return agent, client

    yield _make
    for agent in made:
        agent.close()
