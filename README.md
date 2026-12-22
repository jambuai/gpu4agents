# GPU for Agents

**GPU infrastructure for AI agents and applications.**

**Bring your own models. Run GPU workloads. Control the lifecycle.**

One open-source control plane for your AI agent, application and cloud GPU account. Select the right GPU, provision your model or workload, measure its performance and manage the cost of running it.

[![PyPI](https://img.shields.io/pypi/v/gpu4agents?color=5CBF3A&label=pypi)](https://pypi.org/project/gpu4agents/) [![Python versions](https://img.shields.io/pypi/pyversions/gpu4agents?color=5CBF3A)](https://pypi.org/project/gpu4agents/) [![CI](https://github.com/jambuai/gpu4agents/actions/workflows/ci.yml/badge.svg)](https://github.com/jambuai/gpu4agents/actions/workflows/ci.yml) [![MIT license](https://img.shields.io/badge/license-MIT-5CBF3A)](LICENSE)

[Website](https://gpu4agents.jambu.ai) · [Documentation](https://gpu4agents.jambu.ai/docs/) · [Features](#features) · [Get started](#get-started) · [Changelog](CHANGELOG.md)

<p align="center">
  <img src="site/web/media/platform.svg" alt="GPU for Agents connects agents, apps and terminals to GPU providers for standalone Claude Code, model serving, jobs and queues." width="850" />
</p>

## Choose your workflow

| Use case | What you get |
| --- | --- |
| **Claude Code Standalone** | Your Claude Code session, backed by a compatible model you host. [Guide](docs/WORKFLOWS.md#claude-code-standalone) |
| **Model serving** | Inference endpoints for applications and multimodal models. [Guide](SERVING.md) |
| **GPU jobs** | Remote execution for training, rendering and batch workloads. [Guide](JOBS.md) |
| **GPU queues** | A bounded GPU pool for recurring jobs. [Guide](QUEUE.md) |

## Get started

### Install

| Use your agent | Use your terminal |
| --- | --- |
| [Claude Code · Codex · Gemini CLI · Cursor](https://gpu4agents.jambu.ai/#install) | `uv tool install gpu4agents` |

To add the native plugin to Claude Code, run these in Claude Code (the CLI is installed separately):

```text
/plugin marketplace add jambuai/gpu4agents
/plugin install gpu4agents@gpu4agents
```

Alternatively, use the [shell installer](INSTALL.md) to install the CLI and configure integrations:

```bash
curl -fsSL https://gpu4agents.jambu.ai/install.sh | sh
```

### Connect and run

```bash
gpu login
```

If your shell already aliases `gpu`, use `gpu4agents login`. Installation and offer discovery do not rent compute. After connecting your account, follow the [workflow guide](docs/WORKFLOWS.md) or the [Claude Code Standalone runbook (pt-BR)](docs/RUNBOOK.md).

## Features

| Feature | What it gives you |
| --- | --- |
| **Models & agents** | |
| [Claude Code Standalone](docs/WORKFLOWS.md#claude-code-standalone) | Run compatible open-weights models with the Claude Code client. |
| [Agent integration](docs/AGENTS.md) | Skills and MCP for Claude Code, Codex, Gemini CLI and Cursor. |
| [Model serving](SERVING.md) | Expose chat, vision, image, audio and embedding APIs. |
| [Multiple runtimes & services](SERVING.md) | vLLM, llama.cpp, Hugging Face and custom services; co-host when capacity permits. |
| [Multi-project gateway](docs/WORKFLOWS.md#claude-code-standalone) | Keep a stable local route for each model-backed project. |
| **GPU selection & performance** | |
| [Provider discovery](PROVIDERS.md) | Compare eligible GPU offers across connected providers. |
| [Workload-aware sizing](docs/WORKFLOWS.md#sizing-and-observability) | Estimate VRAM and decode speed from model, context and concurrency. |
| [Runtime recommendations](docs/WORKFLOWS.md#sizing-and-observability) | Review compatible FP8, MTP and hybrid-model settings before provisioning. |
| [Endpoint benchmarks](docs/WORKFLOWS.md#sizing-and-observability) | Measure actual throughput on the GPU you provisioned. |
| **GPU execution** | |
| [Remote jobs](JOBS.md) | Run training, rendering or batch processing; stream logs and retrieve artifacts. |
| [Elastic job queues](QUEUE.md) | Manage bounded pools with job retries and verified outputs. |
| [Application integration](docs/INTEGRATION.md) | Use documented JSON CLI output and model endpoints in your own app. |
| **Lifecycle & operations** | |
| [Budget & lifetime policy](docs/LIFECYCLE.md) | Configure hourly and session limits, idle timeout and maximum lifetime. |
| [Automatic idle retirement](docs/LIFECYCLE.md) | On-machine watchdog manages eligible idle GPUs; active workloads and bounded leases are recognized. |
| [Provisioning progress](docs/USAGE.md) | Track boot stages, estimated readiness and health. |
| [Dashboard & live load](docs/USAGE.md) | Inspect serving requests, instance state, costs and provider operations. |
| [Policy sync & account inventory](docs/USAGE.md) | Reconcile running policies, track machines and review orphan cleanup. |

Built-in GPU providers: **Vast.ai · RunPod · Lambda**. Connect your own account; add other providers through the [adapter contract](PROVIDERS.md).

## Documentation

[Installation](INSTALL.md) · [Workflows](docs/WORKFLOWS.md) · [Model selection](docs/CHOOSING_A_MODEL.md) · [Configuration](docs/CONFIG.md) · [CLI reference](docs/USAGE.md) · [Application integration](docs/INTEGRATION.md) · [Lifecycle](docs/LIFECYCLE.md) · [Changelog](CHANGELOG.md)

Performance recommendations are estimates; measure the actual workload. Provider compute and storage billing depend on the provider. Review the configured limits and prices before renting.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT License](LICENSE) · [Jambu.ai](https://jambu.ai)

Created by [João Gabriel Lima](https://www.linkedin.com/in/joaogabriellima).
