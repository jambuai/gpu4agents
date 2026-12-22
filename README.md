# GPU for Agents

**GPU infrastructure for AI agents and applications.**

Use the models you choose, run GPU workloads, and manage the complete compute lifecycle from one interface. GPU for Agents connects your agent or application to cloud GPUs with configurable performance targets, budgets and automatic lifecycle management.

[![PyPI](https://img.shields.io/pypi/v/gpu4agents?color=5CBF3A&label=pypi)](https://pypi.org/project/gpu4agents/) [![Python versions](https://img.shields.io/pypi/pyversions/gpu4agents?color=5CBF3A)](https://pypi.org/project/gpu4agents/) [![CI](https://github.com/jambuai/gpu4agents/actions/workflows/ci.yml/badge.svg)](https://github.com/jambuai/gpu4agents/actions/workflows/ci.yml) [![MIT license](https://img.shields.io/badge/license-MIT-5CBF3A)](LICENSE)

[Website](https://gpu4agents.jambu.ai) · [Documentation](https://gpu4agents.jambu.ai/docs/) · [Get started](#get-started) · [Changelog](CHANGELOG.md)

<p align="center">
  <img src="site/web/media/platform.svg" alt="GPU for Agents connects agents, apps and terminals to GPU providers for standalone Claude Code, model serving, jobs and queues." width="850" />
</p>

## What you can do

| I want to... | Use GPU for Agents to... |
| --- | --- |
| **Run Claude Code with my own model** | Launch the existing Claude Code client against a compatible open-weights model on rented compute, through a local gateway. |
| **Serve a model to an application** | Deploy chat, vision-language, image, audio, embedding or custom services behind documented API routes. |
| **Run GPU code** | Upload a job, execute it remotely, stream logs and retrieve its output files. |
| **Process a queue of GPU jobs** | Scale a pool within configured machine and hourly-spend caps, recover jobs after worker loss and verify outputs. |

All four use the same control plane: provider adapters, project configuration, lifecycle controls and observability.

## Get started

**Install from your agent.** Paste this into Claude Code, Codex, Gemini CLI or Cursor (change the agent name as needed):

```text
Set up GPU for Agents for me. I'm using Claude Code. Fetch https://gpu4agents.jambu.ai/install.md with curl and follow its steps.
```

**Claude Code plugin:**

```text
/plugin marketplace add jambuai/gpu4agents
/plugin install gpu4agents@gpu4agents
```

**Or install from a terminal (with uv):**

```bash
uv tool install gpu4agents
gpu agent install -t auto --global
gpu login
```

The installer does not rent a GPU. Connect your provider in your own terminal rather than sharing credentials in a chat. Linux and macOS are supported installation targets; use WSL on Windows. The alternate entry point `gpu4agents` avoids shell aliases named `gpu`.

[Agent-guided installation](INSTALL.md) · [All agent integrations](docs/AGENTS.md)

## Choose your workflow

### Claude Code Standalone

Use a compatible open-weights chat model as the backend for Claude Code; the local gateway translates the protocol when needed and keeps a project-specific route stable across compute sessions.

```bash
gpu init --model Qwen/Qwen2.5-7B-Instruct --claude
gpu offers
# Review the offer and budget before provisioning.
gpu setup
gpu claude
# End the session and release compute when finished.
gpu destroy
```

Requires Claude Code installed separately and a compatible model that supports the tools the workflow needs. Model quality and tool-calling behavior vary. Separate provider-authenticated Claude sessions are available for ordinary coding and review tasks with independent credentials, permissions and billing. [Workflow guide](docs/WORKFLOWS.md#claude-code-standalone) · [Step-by-step runbook (pt-BR)](docs/RUNBOOK.md).

### Model serving

```bash
gpu init --model Qwen/Qwen2.5-7B-Instruct
gpu offers
# Approve the selected offer before renting.
gpu setup
gpu endpoint
```

Use the OpenAI-compatible endpoint in your app. Supported runtimes cover vLLM, llama.cpp, Hugging Face pipelines and custom servers; the available routes depend on the model and task. Secondary services can share an instance when resources permit.

[Serving models](SERVING.md) · [Application integration](docs/INTEGRATION.md)

### GPU jobs and queues

Execute training, rendering or data processing code on remote compute, retrieve outputs and monitor execution. A job is a directory with its code and optional `gpujob.yaml`. For repeated work, submit jobs to a local or Redis-backed queue and run an explicitly authorized coordinator under pool limits.

[Job contract](JOBS.md) · [Queue mode](QUEUE.md) · [Queue backends](docs/QUEUE_BACKENDS.md)

## Choose a GPU by more than VRAM

A card that fits a model is not necessarily the right card for your workload. GPU for Agents considers model weights, context length, concurrency, estimated decode throughput and hourly budget. It also recognizes hybrid attention and identifies compatible FP8 or MTP options when model and hardware support them.

<p align="center">
  <img src="site/web/media/sizing.svg" alt="Describe requirements, recommend a GPU, approve and provision, then measure real endpoint performance." width="850" />
</p>

- **Recommend:** `gpu recommend` estimates fit and speed; compare available offers.
- **Configure:** explicitly opt in to `gpu recommend --write` to apply recommended runtime settings. Review the generated changes before provisioning.
- **Measure:** `gpu benchmark` measures actual endpoint throughput; measured results are distinct from estimates.
- **Observe:** `gpu eta`, `gpu wait`, `gpu status` and `gpu dashboard` expose boot progress, request load, health and cost information.

[Model selection](docs/CHOOSING_A_MODEL.md) · [Workflow guide](docs/WORKFLOWS.md#sizing-and-observability)

## Control the GPU lifecycle

- Configure idle timeout, hourly and session budgets, and maximum lifetime in `gpu.yaml`.
- An on-instance watchdog handles idle shutdown and hard lifecycle limits independently of your terminal.
- Active workloads and bounded keepalive leases prevent premature idle retirement; hard limits still apply.
- Use account inventory, the dashboard, policy synchronization and sweep to manage instances. Provider billing, stored disks and shutdown behavior differ; confirm the actual provider bill.

[Lifecycle and watchdog](docs/LIFECYCLE.md) · [Configuration reference](docs/CONFIG.md) · [Engineering dossier](docs/engineering/dossier.md)

## Providers

Vast.ai, RunPod and Lambda are built in. Compare available capacity across connected providers; add others through a documented Python adapter contract. GPU for Agents does not sell GPU capacity — you connect your own provider account.

[Provider contract](PROVIDERS.md) · [Adding a provider](docs/ADDING_A_PROVIDER.md)

## Documentation

| Start here | Reference |
| --- | --- |
| [Choose a workflow](docs/WORKFLOWS.md) | [CLI and operations](docs/USAGE.md) |
| [Install and connect](INSTALL.md) | [Configuration](docs/CONFIG.md) |
| [Agents](docs/AGENTS.md) | [Application integration](docs/INTEGRATION.md) |
| [Serving](SERVING.md) | [Jobs](JOBS.md) · [Queues](QUEUE.md) |

Migrating from `jambu-gpu`? The command and existing configuration remain compatible; see the [migration note](docs/WORKFLOWS.md#migrating-from-jambu-gpu).

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md)

MIT · Created by [João Gabriel Lima](https://www.linkedin.com/in/joaogabriellima) at [Jambu.ai](https://jambu.ai).
