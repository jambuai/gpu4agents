"""The provider API-key env-var names, and a scrub that removes them.

A provider key is needed only by code that talks to the provider. The gateway
daemon forwards to an already-resolved endpoint (a pure state read), and the
``claude`` child does no provider work at all, so neither should carry the key
in its environment. On a multi-account host (the swarm passes a different
account's key per call) a leaked key is also a leaked account.

The names are derived from the built-in providers' ``required_credentials`` so
this never drifts from the providers themselves.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def provider_key_names() -> frozenset[str]:
    """``{"VAST_API_KEY", "RUNPOD_API_KEY", "LAMBDA_API_KEY"}`` — every built-in
    provider's required credential env var."""
    from ..providers.registry import load_builtin_providers

    names: set[str] = set()
    for cls in load_builtin_providers().classes():
        for name in getattr(cls, "required_credentials", []) or []:
            names.add(name)
    return frozenset(names)


def _is_provider_key(name: str, keys: frozenset[str]) -> bool:
    # The exact name, or a profile-scoped variant like VAST_API_KEY__staging.
    return name in keys or any(name.startswith(f"{k}__") for k in keys)


def scrub_provider_keys(env: dict[str, str]) -> dict[str, str]:
    """A copy of ``env`` with every provider key (and its ``__profile`` variants)
    removed. Everything else is kept."""
    keys = provider_key_names()
    return {k: v for k, v in env.items() if not _is_provider_key(k, keys)}
