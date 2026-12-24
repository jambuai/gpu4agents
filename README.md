<p align="center">
  <img src="docs/media/brand/banner.png" alt="GPU for Agents — GPU infrastructure for AI agents and applications, by Jambu.ai Applied Intelligence Lab. An illustrated onça-pintada, the Amazonian jaguar, represents the product." width="100%" />
</p>

**Run Claude Code with your own model. Give your agents access to GPU compute.**

Provision cloud GPUs from your own provider account for language models, image and video generation, computer vision, speech, 3D, training or your own GPU code. Keep the agent you already use; GPU for Agents handles GPU selection, provisioning, monitoring and lifecycle.

[![PyPI](https://img.shields.io/pypi/v/gpu4agents?color=5CBF3A&label=pypi)](https://pypi.org/project/gpu4agents/) [![Python versions](https://img.shields.io/pypi/pyversions/gpu4agents?color=5CBF3A)](https://pypi.org/project/gpu4agents/) [![CI](https://github.com/jambuai/gpu4agents/actions/workflows/ci.yml/badge.svg)](https://github.com/jambuai/gpu4agents/actions/workflows/ci.yml) [![MIT license](https://img.shields.io/badge/license-MIT-5CBF3A)](LICENSE)

[Website](https://gpu4agents.jambu.ai) · [Documentation](https://gpu4agents.jambu.ai/docs/) · [Use cases](#use-cases) · [Get started](#get-started) · [Features](#features) · [Changelog](CHANGELOG.md)

## Platform architecture

<p align="center">
  <a href="docs/ARCHITECTURE.md"><picture>
    <source media="(max-width: 600px)" srcset="docs/media/platform-mobile.svg" />
    <img src="docs/media/platform.svg" alt="AI agents and applications connect to GPU for Agents for GPU selection, model serving, remote jobs, agent execution, elastic queues and lifecycle management. Run compatible language, image and video, audio, computer vision, 3D, rendering, training and CUDA workloads on connected providers." width="850" />
  </picture></a>
</p>

## Two ways to use GPU for Agents

<p align="center">
  <a href="docs/WORKFLOWS.md#claude-code-standalone"><img src="docs/media/flow-claude-standalone.svg" alt="gpu claude launches Claude Code Standalone, connected through a local gateway to your independently hosted compatible model." width="400" /></a>
  <a href="docs/AGENTS.md"><img src="docs/media/flow-agent-tool.svg" alt="Your agent keeps its existing model and uses GPU for Agents for supported model APIs, custom servers, GPU jobs and queues." width="400" /></a>
</p>

| | |
| --- | --- |
| **Claude Code Standalone** | Choose a compatible model, provision its GPU and launch Claude Code with `gpu claude`. The launcher configures the model and gateway for you. |
| **GPU as a tool** | Keep your agent's current model. Give Claude Code, Codex, Gemini CLI or Cursor the tools to manage GPUs, serve specialized models, run jobs and retrieve results. |

Other clients can connect to a hosted model if they support its endpoint protocol and configurable base URL. Applications can use the same infrastructure via the [CLI and model APIs](docs/INTEGRATION.md).

## Use cases

<p align="center">
  <a href="docs/media/flow-coding-agents.svg"><img src="docs/media/flow-coding-agents.svg" alt="GPU4Agents workload map: language, multimodal, image, video, audio, detection, tracking, segmentation, pose, depth, 3D, embeddings, rendering, training and custom CUDA workloads." width="100%" /></a>
</p>

| Workload | Example models / tools | What you can build |
| --- | --- | --- |
| Language and multimodal | Qwen, Llama, Qwen-VL, LLaVA | Coding, evaluations, document and image understanding. [Serving](SERVING.md) |
| Image and video generation | FLUX, SDXL, Wan, HunyuanVideo | Storyboards, product images, generated clips, image-to-video. [Serving](SERVING.md) · [Jobs](JOBS.md) |
| Audio and speech | Whisper, compatible TTS models | SRT/VTT subtitles, translated transcripts, narration. [Serving](SERVING.md) |
| Detection, segmentation and tracking | YOLO, RT-DETR, SAM 2 | Object detection, masks, tracking and rotoscoping. [Pipelines](SERVING.md) · [Jobs](JOBS.md) |
| Pose, depth and 3D | ViTPose, RTMPose, Depth Anything, TRELLIS | Keypoints, motion analysis, depth maps and 3D assets. [Jobs](JOBS.md) · [Custom servers](SERVING.md#4-your-own-server-runtimeengine-custom) |
| Embeddings and retrieval | BGE, Sentence Transformers | Semantic search, RAG and document indexing. [Serving](SERVING.md) |
| Rendering and processing | Blender, FFmpeg with CUDA | Rendering, transcoding and GPU batch processing. [Jobs](JOBS.md) |
| Training and general GPU compute | PyTorch, JAX, your CUDA code | Fine-tuning, simulations, benchmarks and custom computations. [Jobs](JOBS.md) · [Queues](QUEUE.md) |

Use supported model APIs, write a custom server for a specialized model, or run your own GPU program as a remote job. Bring your own model in any workload category. The named models are examples, not a fixed catalog: GPU for Agents can run any model or program compatible with your selected GPU environment, using built-in APIs, custom servers or jobs.

### Example: video production

<p align="center">
  <img src="docs/media/flow-applications.svg" alt="GPU-powered video production: subtitles, object tracking, pose estimation, segmentation, generated images and clips, voice synthesis, rendering and transcoding." width="850" />
</p>

Your agent or application defines the pipeline. GPU for Agents supplies the compute, model endpoints, job execution, artifacts and queue management. A video workflow can analyze existing footage as well as generate new content. Specialized pipelines (for example, Wan or ViTPose) can run through user-supplied jobs or custom servers.

### Cybersecurity & security research

<p align="center">
  <img src="docs/media/flow-security-research.svg" alt="GPU4Agents provisions a chosen compatible model for Claude Code Standalone, supporting authorized security engineering and isolated research." width="850" />
</p>

Run Claude Code Standalone against an independently hosted, compatible open-weight model for your team's security engineering workflow. Select and evaluate the model for secure code review, vulnerability triage, security log analysis and remediation regression tests. Use your own GPU provider account and keep the laboratory scope, data access and permissions under your control.

**Security tooling:** [Semgrep](https://docs.semgrep.dev/) for code analysis and AppSec triage, [Trivy](https://trivy.dev/) for infrastructure and container security checks, [OSV-Scanner](https://google.github.io/osv-scanner/) for dependency vulnerabilities, and [OpenSSF Scorecard](https://github.com/ossf/scorecard) for software supply-chain practices. These are external tools, not bundled GPU4Agents features. See the [security research landscape](docs/WORKFLOWS.md#security-tooling-and-research-landscape) for related agentic frameworks, including Decepticon and ARTEX.

**Jambu.ai ecosystem:** [Pentest Harness](https://github.com/jambuai/pentest-harness) is a companion research prototype for authorized, isolated security assessments. GPU4Agents supplies model infrastructure; the harness defines the research environment. [Standalone workflow](docs/WORKFLOWS.md#claude-code-standalone).

**Why GPU for Agents?** Rent the right GPU for each task in your own account. Review pricing before renting, track the workload and automatically retire eligible idle compute.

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

### Launch Claude Code Standalone

With Claude Code installed and your GPU account connected:

```bash
gpu init --model Qwen/Qwen2.5-7B-Instruct --claude
gpu validate
gpu offers
```

Review the offers and configured budget before renting:

```bash
gpu setup
gpu claude
```

Choose a model with suitable tool-call support and context length. See the [standalone guide](docs/WORKFLOWS.md#claude-code-standalone) and [runbook (pt-BR)](docs/RUNBOOK.md).

### Give your agent a GPU task

After installing the agent integration and restarting your agent, give it a real task:

```text
Extract the audio from my videos and transcribe it with Whisper.
Find a suitable GPU and show me the price before renting.
Return SRT subtitles and release the compute when finished.
```

Your agent keeps its existing model, builds the workflow and uses GPU for Agents for infrastructure. [All workflow guides](docs/WORKFLOWS.md).

## Features

| Feature | What it gives you |
| --- | --- |
| **Models & agents** | |
| [Claude Code Standalone](docs/WORKFLOWS.md#claude-code-standalone) | Launch the Claude Code client against your compatible hosted model with `gpu claude`. |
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
| [Remote jobs](JOBS.md) | Run training, video generation, rendering or batch processing; stream logs and retrieve artifacts. |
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

[Documentation index](docs/README.md) · [Architecture](docs/ARCHITECTURE.md)

[Installation](INSTALL.md) · [Workflows](docs/WORKFLOWS.md) · [Model selection](docs/CHOOSING_A_MODEL.md) · [Configuration](docs/CONFIG.md) · [CLI reference](docs/USAGE.md) · [Application integration](docs/INTEGRATION.md) · [Lifecycle](docs/LIFECYCLE.md) · [Changelog](CHANGELOG.md)

Performance recommendations are estimates; measure the actual workload. Provider compute and storage billing depend on the provider. Review the configured limits and prices before renting.

## Research

The lab maintains a [living research and market evidence register](docs/RESEARCH.md) on GPU provisioning, model serving, and agentic workloads, alongside [reproducible project benchmarks](benchmarks/fetch-rate/README.md). It separates published research and industry evidence from measurements made with GPU for Agents.

## A note from the author

I've been experimenting with coding agents backed by my own models, and I wanted to reuse the same GPU infrastructure for other models and workloads. GPU for Agents grew from that work. If you're building with independently hosted models or giving agents access to GPU compute, I'd love to hear how you use it.

— **João Gabriel Lima**, Jambu.ai

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT License](LICENSE) · [Media kit](docs/media/brand/social/README.md) · [Jambu.ai](https://jambu.ai) · [Author](https://www.linkedin.com/in/joaogabriellima)
