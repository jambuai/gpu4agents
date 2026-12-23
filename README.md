# GPU for Agents

<p align="center">
  <img src="site/web/media/brand/banner.png" alt="GPU for Agents — GPU infrastructure for AI agents and applications, by Jambu.ai Applied Intelligence Lab. An illustrated poraquê, the Amazonian electric eel, represents the product." width="100%" />
</p>

**Bring your own models. Run GPU workloads. Control the lifecycle.**

Give your coding agent access to cloud GPUs, run Claude Code with a compatible model you host, or serve models and execute jobs from your application. GPU for Agents manages the compute in your own provider account.

[![PyPI](https://img.shields.io/pypi/v/gpu4agents?color=5CBF3A&label=pypi)](https://pypi.org/project/gpu4agents/) [![Python versions](https://img.shields.io/pypi/pyversions/gpu4agents?color=5CBF3A)](https://pypi.org/project/gpu4agents/) [![CI](https://github.com/jambuai/gpu4agents/actions/workflows/ci.yml/badge.svg)](https://github.com/jambuai/gpu4agents/actions/workflows/ci.yml) [![MIT license](https://img.shields.io/badge/license-MIT-5CBF3A)](LICENSE)

[Website](https://gpu4agents.jambu.ai) · [Documentation](https://gpu4agents.jambu.ai/docs/) · [Use cases](#use-cases) · [Get started](#get-started) · [Features](#features) · [Changelog](CHANGELOG.md)

## Use cases

| What you want to do | How GPU for Agents helps |
| --- | --- |
| **Compare two models on your own test set** | Ask Claude Code, Codex or another supported agent to provision GPUs, run your evaluation and collect results, using your account. [Guide](docs/AGENTS.md) |
| **Run Claude Code with your own model** | Keep the Claude Code client and connect it to a compatible open-weights model hosted on a cloud GPU. [Guide](docs/WORKFLOWS.md#claude-code-standalone) |
| **Size a GPU for long context and concurrent requests** | Specify context length and concurrency. Compare eligible GPUs, review runtime settings and measure actual throughput. [Guide](docs/WORKFLOWS.md#sizing-and-observability) |
| **Add transcription or image generation to your app** | Deploy a supported model on your cloud GPU and connect your application through its OpenAI-compatible API. [Guide](SERVING.md) |
| **Fine-tune a model without a local GPU** | Send your training script to a remote GPU. Stream logs and retrieve checkpoints and metrics when it finishes. [Guide](JOBS.md) |
| **Process a stream of video or audio jobs** | Submit independent jobs to a bounded GPU pool. Retry failed jobs, retrieve verified outputs and scale down as demand falls. [Guide](QUEUE.md) |

**Why GPU for Agents?** Use your own cloud GPU account without manually provisioning a machine for every workload. Review pricing before renting, track the workload, and automatically retire eligible idle compute.

### How it works

<p align="center">
  <a href="docs/AGENTS.md"><img src="site/web/media/flow-coding-agents.svg" alt="Coding agent requests an experiment; GPU4Agents helps approve an offer, provision and run, collect results and release compute." width="280" /></a>
  <a href="docs/WORKFLOWS.md#claude-code-standalone"><img src="site/web/media/flow-claude-standalone.svg" alt="Claude Code Standalone routes through the GPU4Agents local gateway to a compatible open-weights model on your cloud GPU." width="280" /></a>
  <a href="docs/INTEGRATION.md"><img src="site/web/media/flow-applications.svg" alt="An app uses GPU4Agents to manage model APIs, individual GPU jobs or a bounded pool; inference requests go directly to the model endpoint." width="280" /></a>
</p>

<details>
<summary>Platform architecture</summary>

<p align="center">
  <img src="site/web/media/platform.svg" alt="GPU for Agents connects agents, apps and terminals to GPU providers for standalone Claude Code, model serving, jobs and queues." width="850" />
</p>

</details>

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

If your shell already aliases `gpu`, use `gpu4agents login`. Installation and offer discovery do not rent compute. After connecting your account, choose a use case above.

### Try it with your coding agent

After installing the agent integration and restarting your agent, give it a real task:

```text
Compare Qwen 7B and Llama 8B on my 50 test prompts.
Find a suitable GPU and show me the price before renting.
Report the evaluation results and release the compute when finished.
```

Your agent can build the evaluation, use GPU for Agents for infrastructure, and return the results. [Standalone runbook (pt-BR)](docs/RUNBOOK.md) · [All workflow guides](docs/WORKFLOWS.md).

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
