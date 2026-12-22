# GPU for Agents

**GPU infrastructure for AI agents and applications.**

Bring your own models. Run GPU workloads. Control the lifecycle.

GPU for Agents connects AI coding agents, applications and terminals to your cloud GPU account through one open-source control plane.

| Workflow | What you get |
| --- | --- |
| Claude Code Standalone | Use the Claude Code client with a compatible model you host. |
| Model serving | Deploy chat, vision, image, audio and embedding endpoints. |
| GPU jobs | Execute remote workloads, stream logs and retrieve artifacts. |
| GPU queues | Manage bounded GPU pools with retries and result verification. |

## Install

```bash
uv tool install gpu4agents
gpu login
```

If your shell already aliases `gpu`, use `gpu4agents login`.

Or use the [agent-specific installer](https://gpu4agents.jambu.ai/#install) for Claude Code, Codex, Gemini CLI and Cursor.

## Features

- GPU offer discovery with built-in Vast.ai, RunPod and Lambda adapters.
- Workload-aware sizing, runtime recommendations and endpoint benchmarks.
- Agent skills, MCP, CLI and JSON output for application integration.
- Model endpoints, remote jobs, and queues.
- Budget and lifecycle policies, idle retirement, progress and dashboard.

[Website](https://gpu4agents.jambu.ai/) · [Feature matrix](https://github.com/jambuai/gpu4agents#features) · [Documentation](https://gpu4agents.jambu.ai/docs/) · [Getting started](https://github.com/jambuai/gpu4agents/blob/main/INSTALL.md) · [GitHub](https://github.com/jambuai/gpu4agents)

Open source under the MIT license, by [Jambu.ai](https://jambu.ai).
