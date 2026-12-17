"""Credential resolution, incl. GPU_CREDENTIALS=env-only strict mode (0.22.0)."""

from __future__ import annotations

from gpu4agents.core.credentials import CredentialResolver


def test_env_only_ignores_project_dotenv(tmp_path, monkeypatch):
    # On a multi-account host the key comes from the env per call; a stray
    # project .env must not silently stand in for a missing one.
    (tmp_path / ".env").write_text("VAST_API_KEY=fromfile\n")
    monkeypatch.setenv("GPU_CREDENTIALS", "env-only")
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    r = CredentialResolver(tmp_path)
    assert r.get("VAST_API_KEY") is None
    assert "VAST_API_KEY" in r.missing(["VAST_API_KEY"])
    assert r.describe_sources() == ["environment variables"]


def test_env_only_still_reads_environment(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("VAST_API_KEY=fromfile\n")
    monkeypatch.setenv("GPU_CREDENTIALS", "env-only")
    monkeypatch.setenv("VAST_API_KEY", "fromenv")
    r = CredentialResolver(tmp_path)
    assert r.get("VAST_API_KEY") == "fromenv"


def test_default_mode_reads_project_dotenv(tmp_path, monkeypatch):
    # Regression guard: without the flag, the file fallback is unchanged.
    (tmp_path / ".env").write_text("VAST_API_KEY=fromfile\n")
    monkeypatch.delenv("GPU_CREDENTIALS", raising=False)
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    r = CredentialResolver(tmp_path)
    assert r.get("VAST_API_KEY") == "fromfile"
