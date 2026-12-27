"""model.id -> vLLM ``--reasoning-parser`` heuristics.

A "thinking" model streams its chain of thought and then its answer. Without a
reasoning parser vLLM leaves both in ``message.content``, so every client - an
OpenAI SDK call, and Claude Code through the gateway - sees the raw thinking
leak in front of the answer (``...</think>  The answer``). With the right
parser vLLM splits the thinking into ``reasoning_content`` and leaves
``content`` clean, which is what agent tools want.

Lives in ``core`` (not ``runtime``) so both the vLLM runtime and
``core/model_inspect.py`` can reach it, keeping Provider != Runtime != Core a
one-way dependency - the same place ``tool_parsers.py`` sits.

Source: https://docs.vllm.ai/en/latest/features/reasoning_outputs/ - keep this
in sync when vLLM adds parsers; override with runtime.reasoning_parser for
anything not recognized here.
"""

from __future__ import annotations

_REASONING_PARSER_HINTS: tuple[tuple[str, str], ...] = (
    # Qwen3.5/3.6/3.8 point-releases pre-fill `<think>\n` in the generation
    # prompt, so the model emits reasoning and then `</think>` with no opening
    # tag in the output - the DeepSeek-R1 shape, which `deepseek_r1` parses,
    # not `qwen3` (that one looks for the opening tag). Confirmed empirically on
    # xtools-at/Qwensploit-V2-27B-CyberSecurity-Qwen3.8: with --reasoning-parser
    # deepseek_r1, message.content comes back clean and tool calls still parse;
    # without it the `</think>` block leaked into every answer, including
    # Claude Code's.
    ("qwen3.8", "deepseek_r1"),
    ("qwen3_8", "deepseek_r1"),
    ("qwen3.6", "deepseek_r1"),
    ("qwen3_6", "deepseek_r1"),
    ("qwen3.5", "deepseek_r1"),
    ("qwen3_5", "deepseek_r1"),
    # Per vLLM's docs (not re-verified here).
    ("deepseek-r1", "deepseek_r1"),
    ("deepseek_r1", "deepseek_r1"),
    ("qwq", "deepseek_r1"),
    ("qwen3", "qwen3"),  # original dash-versioned Qwen3 (e.g. Qwen3-8B)
)


def guess_reasoning_parser(model_id: str) -> "str | None":
    """Best-effort ``--reasoning-parser`` guess from a HuggingFace repo id.

    Returns None for a model we don't recognize as a thinking model, so a
    plain chat model is served exactly as before.
    """
    lowered = model_id.lower()
    # Qwen's 2507 Instruct releases do not think: a reasoning parser files their
    # whole answer as reasoning and leaves `content` empty (Qwen/Qwen3-30B-A3B-
    # Instruct-2507 under --reasoning-parser qwen3, 2026-12-22). Their Thinking
    # twins keep the parser.
    if "instruct-2507" in lowered:
        return None
    for needle, parser in _REASONING_PARSER_HINTS:
        if needle in lowered:
            return parser
    return None
