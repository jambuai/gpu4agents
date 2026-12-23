# GPU for Agents

**Run Claude Code with your own model. Give your agents access to GPU compute.**

Provision GPUs in your own provider account for model serving, jobs and recurring workloads.

- **Claude Code Standalone:** `gpu claude` launches your installed Claude Code with a compatible independently hosted model and local gateway. [Guide](https://github.com/jambuai/gpu4agents/blob/main/docs/WORKFLOWS.md#claude-code-standalone)
- **GPU as a tool:** keep your existing Claude Code, Codex, Gemini CLI or Cursor model and let the agent provision GPUs, serve models and run specialized jobs. [Integration](https://github.com/jambuai/gpu4agents/blob/main/docs/AGENTS.md)

## Use cases

| Workload | Examples | Output |
| --- | --- | --- |
| Language and vision | Qwen, Llama, compatible VLMs | Code, document analysis, evaluation |
| Image | SDXL, FLUX | Thumbnails, storyboards and assets |
| Audio | Whisper, compatible TTS | Subtitles and narration |
| Video | Your video pipeline (e.g. Wan2.1 via custom jobs) | Generated clips and renders |
| Training | Your PyTorch scripts | Checkpoints and metrics |
| Batch processing | Your media jobs | Artifacts from a bounded GPU pool |

[Model serving](https://github.com/jambuai/gpu4agents/blob/main/SERVING.md) · [GPU jobs](https://github.com/jambuai/gpu4agents/blob/main/JOBS.md) · [Job queues](https://github.com/jambuai/gpu4agents/blob/main/QUEUE.md)

## Install

```bash
uv tool install gpu4agents
gpu login
```

If your shell already aliases `gpu`, use `gpu4agents login`.

Or use the [agent-specific installer](https://gpu4agents.jambu.ai/#install) for Claude Code, Codex, Gemini CLI and Cursor.

To launch Claude Code Standalone, with Claude Code already installed:

```bash
gpu init --model Qwen/Qwen2.5-7B-Instruct --claude
gpu validate
gpu offers
```

Review the offers and configured budget, then run:

```bash
gpu setup
gpu claude
```

## Features

- GPU offer discovery with built-in Vast.ai, RunPod and Lambda adapters.
- Workload-aware sizing, runtime recommendations and endpoint benchmarks.
- Agent skills, MCP, CLI and JSON output for application integration.
- Model endpoints, remote jobs, and queues.
- Budget and lifecycle policies, idle retirement, progress and dashboard.

[Website](https://gpu4agents.jambu.ai/) · [Feature matrix](https://github.com/jambuai/gpu4agents#features) · [Documentation](https://gpu4agents.jambu.ai/docs/) · [Getting started](https://github.com/jambuai/gpu4agents/blob/main/INSTALL.md) · [GitHub](https://github.com/jambuai/gpu4agents)

Open source under the MIT license, by [Jambu.ai](https://jambu.ai).
