"""Embedded role prompts for delegated Claude Code sessions.

A role is a system prompt the library owns, shipped as a markdown file under
``roles/``. ``gpu spawn-claude --role <name>`` injects it with
``--append-system-prompt``; ``gpu agent role <name>`` prints it. Keeping the
text in the package means the orchestrator's instructions never depend on a
user pasting them.
"""

from __future__ import annotations

from pathlib import Path

from ..core.errors import ConfigError

_ROLES_DIR = Path(__file__).parent / "roles"


def role_names() -> list[str]:
    """The roles shipped with the package, sorted."""
    if not _ROLES_DIR.is_dir():
        return []
    return sorted(p.stem for p in _ROLES_DIR.glob("*.md"))


def role_prompt(name: str) -> str:
    """The system prompt for ``name``. Raises ConfigError for an unknown role.

    ``name`` must be one of ``role_names()`` exactly - never a path - so a value
    like ``../skill/SKILL`` cannot load an arbitrary ``.md`` as the prompt.
    """
    if name not in role_names():
        available = ", ".join(role_names()) or "none"
        raise ConfigError(f"unknown role '{name}'; available: {available}")
    return (_ROLES_DIR / f"{name}.md").read_text().strip()
