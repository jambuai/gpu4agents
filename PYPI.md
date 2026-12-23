# GPU for Agents

**GPU infrastructure for AI agents and applications.**

Bring your own models. Run GPU workloads. Control the lifecycle.

Give your coding agent access to cloud GPUs, or use the same infrastructure from your application. Provision, monitor and retire compute in your own GPU provider account.

## Use cases

| What you want to do | How it helps |
| --- | --- |
| [Compare two models on your own test set](https://github.com/jambuai/gpu4agents/blob/main/docs/AGENTS.md) | Let your agent provision cloud GPUs and run the evaluation. |
| [Run Claude Code with your own model](https://github.com/jambuai/gpu4agents/blob/main/docs/WORKFLOWS.md#claude-code-standalone) | Connect Claude Code Standalone to a compatible hosted model. |
| [Size a GPU for long context and concurrent requests](https://github.com/jambuai/gpu4agents/blob/main/docs/WORKFLOWS.md#sizing-and-observability) | Compare memory and throughput estimates, then measure your running endpoint. |
| [Add transcription or image generation to your app](https://github.com/jambuai/gpu4agents/blob/main/SERVING.md) | Serve supported models via OpenAI-compatible APIs. |
| [Fine-tune a model without a local GPU](https://github.com/jambuai/gpu4agents/blob/main/JOBS.md) | Execute your training code remotely and retrieve artifacts. |
| [Process a stream of video or audio jobs](https://github.com/jambuai/gpu4agents/blob/main/QUEUE.md) | Run recurring jobs on a bounded GPU pool with retries. |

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
