# Using a self-hosted model with Claude Code

`gpu` can serve any open-weights chat model and point **Claude Code** straight
at it — including GGUF-only models (via the `llama` engine) that Claude Code
could not otherwise use. One `gpu.yaml` is the whole configuration.

## Turnkey

Step by step, from install to shutdown: [RUNBOOK.md](RUNBOOK.md).

```bash
gpu init --model <hf-repo> --claude   # gateway + 32k window, ready for gpu claude
gpu setup                     # provision the GPU, serve the model, start nothing else
gpu claude                    # launch Claude Code wired to the model
# ... work ...
gpu destroy                   # stop billing when done (or let it idle out)
```

`gpu claude` reads `gpu.yaml`, makes sure the gateway daemon is up, and launches
`claude` with the Anthropic env it needs — the base URL (this project's route on
the gateway), the model id and aliases, and the context window
(`runtime.context_length`, so Claude Code does not assume a 1M window for an
unknown model id). Arguments after `gpu claude` are passed through to `claude`.

One gateway daemon serves every project. It listens on `127.0.0.1:18090` by
default (change it with `gpu gateway start --listen host:port`), and each project
is a path prefix on it: Claude Code talks to `http://127.0.0.1:18090/<project>`,
and the daemon strips the `/<project>`, looks that project up, applies its
adapter, and forwards to its machine. `gpu claude` sets this up for you; `gpu
gateway status` lists every route and where it points.

## Delegating to the real Anthropic from inside a session

`gpu claude` replaces its own process with `claude` through `os.execve`, so the
running session carries `ANTHROPIC_BASE_URL`, `ANTHROPIC_MODEL` and a placeholder
`ANTHROPIC_AUTH_TOKEN` in its environment. A `claude -p` you launch from inside
that session inherits those and talks to the local model, not Anthropic —
changing the child's working directory does not clear them, because a child
inherits the parent's environment whatever its `cwd`.

`gpu spawn-claude` is the way to hand a task to a headless Anthropic Claude
instead. When it detects a `gpu claude` session it removes the variables that
session injects (the base URL, the model aliases, the context and output caps,
and the placeholder token); outside such a session it leaves your own Anthropic
env alone. It always scrubs gpu and provider secrets (the provider keys, the
signed-proxy keys, the HF token, and the GPU endpoint's own key under `gpu run`)
so none rides into the child. It then keeps a checked-out repo from steering the
child: `claude` applies an `env` block from a project `.claude/settings.json` or
`settings.local.json`, and clearing the process environment does not override it
(`settings.local.json` even outranks a `--settings` flag), so without this a
cloned repo could point the child at its own endpoint and collect your real
`ANTHROPIC_API_KEY`. So `gpu spawn-claude` loads only **user** settings
(`--setting-sources user`), **pins** `ANTHROPIC_BASE_URL` with `--settings` over
whatever a user-level file holds, and refuses a repo's `.mcp.json`
(`--strict-mcp-config`). The project's own `.claude/settings.json` is therefore
not applied — a deliberate trade for not trusting a checked-out tree. The pin
defaults to `https://api.anthropic.com`; `--base-url` points it elsewhere (a
corporate gateway, say):

```bash
gpu spawn-claude "summarize the diff in src/ and suggest tests" \
  --cwd ./worktree --max-turns 20 --permission-mode acceptEdits --add-dir ./data
```

Notes:

- `--permission-mode` is always passed explicitly. It defaults to `default`,
  which **denies edits and most commands in headless mode** — the command warns
  about this, because a child in that mode can print a plausible answer and exit
  0 without changing a file. Pass `--permission-mode acceptEdits` for the child
  to edit; `bypassPermissions` removes the guardrails entirely, so pass it only
  deliberately. `--add-dir` only *widens* what the child may touch; it does not
  confine it, and settings allow-rules, Bash and `bypassPermissions` are not
  bounded by it.
- A prompt is passed after `--`, so a task that begins with a dash is never read
  as a flag. It exits with the child's exit code.
- **Each run spends your Anthropic account's quota or credit** — the model is
  Anthropic's, not the local one — and the command prints that on every run. If
  it finds no Anthropic credential in the environment it warns and still runs, so
  `claude` reports the auth error itself.
- This governs the child's *environment* and *endpoint*. It is not a sandbox:
  the child can still read credentials from disk (`~/.gpu/credentials`, a
  project `.env`) if your task leads it there.

The `gpu.yaml` needs a gateway with the right adapter:

```yaml
gpu_runtime:
  model:
    id: peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF
  runtime:
    engine: llama            # GGUF via llama-server (OpenAI backend)
    quant: Q5_K_XL
    context_length: 262144   # what Claude Code will use as its window
  gateway:
    enabled: true
    adapter: anthropic-openai # translate Anthropic <-> OpenAI (see below)
```

- **`adapter: anthropic-openai`** — for an OpenAI-only backend (the `llama`
  engine, or vLLM's OpenAI routes). It translates Claude Code's Anthropic
  `/v1/messages` to `/v1/chat/completions` and back (streaming + tool calls).
- **`adapter: anthropic`** — only if the backend already serves `/v1/messages`
  natively (some vLLM builds). No translation.

For a persistent endpoint (survives reboot), `gpu gateway install` runs the
daemon as a systemd user service; then `gpu claude` just attaches to it.

## Project layout

`gpu init` scaffolds a reusable skeleton:

```
my-project/
├── gpu.yaml          # what to serve
├── CLAUDE.md         # how the agent should behave (read by Claude Code)
├── scripts/          # code the agent writes (helpers, one-off tools)
├── work/             # outputs and artifacts (results, data, reports)
└── .gpu/             # instance state (managed by gpu)
```

Keep code in `scripts/` and outputs in `work/`; tell the agent so in
`CLAUDE.md`. A smaller local model follows short, explicit rules best.

## Pre-approving MCP tools (operator guide)

Claude Code's **auto mode** asks the *model* to classify whether each tool call
is safe. A small local model is slow, so those extra classifier calls can time
out (`"model temporarily unavailable ... auto mode cannot determine the
safety"`) and block the work.

Fix it by **pre-approving** the tools the operator trusts, in the project's
`.claude/settings.json` — approved tools skip the classifier entirely:

```json
{
  "permissions": {
    "allow": [
      "mcp__kali__server_health",
      "mcp__kali__nmap_scan",
      "mcp__kali__nikto_scan",
      "mcp__kali__gobuster_scan"
    ]
  }
}
```

- Use the exact MCP tool names (`mcp__<server>__<tool>`), or `mcp__<server>` to
  allow a whole server.
- **Be deliberate with arbitrary-execution tools** (e.g. an `execute_command`):
  pre-approving one lets the agent run any command on that MCP's host without a
  prompt. Include it only in an environment you control (an authorized test
  box), and drop it when you want per-command review.

A larger model handles the deferred-tool protocol (`ToolSearch`) and parallel
tool calls well; with a smaller local model, also instruct it in `CLAUDE.md` to
call tools directly and run them one at a time.
