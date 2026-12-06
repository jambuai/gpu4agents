"""`gpu providers switch` and `gpu providers offers` - fast provider migration."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from gpu4agents.cli.main import app
from gpu4agents.providers.registry import registry
from tests.fakes import FakeProvider

runner = CliRunner()


# The CLI builds a fresh Context (and so a fresh provider instance) per
# invoke; FakeProvider's rented instances live on `self.instances`, reset
# each time. A test that calls `setup` in one invoke and `status`/`switch`
# in the next needs that state to survive across instances of the SAME
# class - so these keep it on the class instead, cleared per test by
# `_project` to avoid leaking between tests.
class _SharedProvider(FakeProvider):
    def __init__(self, config, credentials) -> None:
        super().__init__(config, credentials)
        self.instances = type(self)._shared_instances


class Alpha(_SharedProvider):
    name = "alpha"
    display_name = "Alpha Cloud"
    required_credentials: list[str] = []
    _shared_instances: dict = {}


class Beta(_SharedProvider):
    name = "beta"
    display_name = "Beta Cloud"
    required_credentials: list[str] = []
    _shared_instances: dict = {}


class Gamma(_SharedProvider):
    name = "gamma"
    display_name = "Gamma Cloud"
    required_credentials = ["GAMMA_API_KEY"]
    _shared_instances: dict = {}


def _register(monkeypatch, *provider_classes):
    monkeypatch.setattr(registry, "_providers", dict(registry._providers))
    for cls in provider_classes:
        registry.register(cls)


def _project(tmp_path, monkeypatch, *, provider="alpha", provider_classes=()):
    _register(monkeypatch, Alpha, Beta, Gamma, *provider_classes)
    for cls in (Alpha, Beta, Gamma):
        cls._shared_instances.clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPU_PROVIDER", raising=False)
    monkeypatch.delenv("GAMMA_API_KEY", raising=False)
    assert runner.invoke(
        app, ["init", "--provider", provider, "--model", "Qwen/Qwen2.5-0.5B-Instruct"]
    ).exit_code == 0


def test_switch_writes_the_new_provider_name(tmp_path, monkeypatch):
    _project(tmp_path, monkeypatch)
    result = runner.invoke(app, ["--json", "providers", "switch", "beta"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["from"] == "alpha" and payload["to"] == "beta"
    assert "name: beta" in (tmp_path / "gpu.yaml").read_text()


def test_switch_also_sets_profile_when_given(tmp_path, monkeypatch):
    _project(tmp_path, monkeypatch)
    result = runner.invoke(app, ["providers", "switch", "beta", "--profile", "work"])
    assert result.exit_code == 0, result.output
    text = (tmp_path / "gpu.yaml").read_text()
    assert "name: beta" in text and "profile: work" in text


def test_switch_refuses_an_unconnected_target(tmp_path, monkeypatch):
    _project(tmp_path, monkeypatch)
    result = runner.invoke(app, ["providers", "switch", "gamma"])
    assert result.exit_code != 0
    assert "GAMMA_API_KEY" in result.output
    assert "gpu login --provider gamma" in " ".join(result.output.split())
    assert "name: alpha" in (tmp_path / "gpu.yaml").read_text()  # unchanged


def test_switch_refuses_an_unknown_provider(tmp_path, monkeypatch):
    _project(tmp_path, monkeypatch)
    result = runner.invoke(app, ["providers", "switch", "nope"])
    assert result.exit_code != 0
    assert "unknown provider" in result.output


def test_switch_refuses_while_the_current_provider_still_has_a_live_instance(tmp_path, monkeypatch):
    _project(tmp_path, monkeypatch)
    assert runner.invoke(app, ["setup", "--no-wait"]).exit_code == 0
    result = runner.invoke(app, ["providers", "switch", "beta"])
    assert result.exit_code != 0
    assert "gpu destroy" in result.output or "gpu stop" in result.output
    assert "name: alpha" in (tmp_path / "gpu.yaml").read_text()  # unchanged

    forced = runner.invoke(app, ["providers", "switch", "beta", "--force"])
    assert forced.exit_code == 0, forced.output
    assert "name: beta" in (tmp_path / "gpu.yaml").read_text()


def test_switch_ignores_the_current_providers_instance_when_switching_to_itself(tmp_path, monkeypatch):
    _project(tmp_path, monkeypatch)
    assert runner.invoke(app, ["setup", "--no-wait"]).exit_code == 0
    # only the profile changes - alpha's own live instance is not a blocker
    result = runner.invoke(app, ["providers", "switch", "alpha", "--profile", "other"])
    assert result.exit_code == 0, result.output
    assert "profile: other" in (tmp_path / "gpu.yaml").read_text()


def test_offers_compares_connected_providers_and_skips_the_rest(tmp_path, monkeypatch):
    _project(tmp_path, monkeypatch)
    result = runner.invoke(app, ["--json", "providers", "offers"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    providers_seen = {row["provider"] for row in payload["offers"]}
    assert "alpha" in providers_seen and "beta" in providers_seen
    assert any("gamma" in note and "GAMMA_API_KEY" in note for note in payload["skipped"])
    # cheapest first
    assert payload["offers"] == sorted(payload["offers"], key=lambda r: r["hourly_cost_usd"])
