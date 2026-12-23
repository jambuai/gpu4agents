# Choose your workflow

GPU for Agents is a provider-neutral control plane for GPU workloads. Start with
the outcome you need, not the list of commands.

![Platform overview](../site/web/media/platform.svg)

## Install once

Follow [INSTALL.md](../INSTALL.md) to install the CLI and the optional agent
integration. Connect your own GPU provider in a terminal with `gpu login`.
Installation and offer discovery do not rent a machine. Review each workload's
configuration, price and limits before approving a rental.

## Claude Code Standalone

Use your installed Claude Code with a compatible independently hosted chat model.
After connecting a provider account, initialize a project:

```bash
gpu init --model Qwen/Qwen2.5-7B-Instruct --claude
gpu validate
gpu offers
```

Review offers and budget before renting. Once approved:

```bash
gpu setup
gpu claude
```

The launcher configures Claude Code to use the project's model and local
gateway. The gateway maintains separate project routes and adapts protocol
when needed. Select a model with appropriate tool-call support and context
length for the coding task. Other clients may use compatible model endpoints
when they allow configurable URLs and support the endpoint protocol.

[Portuguese runbook](RUNBOOK.md)

### Cybersecurity and security research

Use the independently hosted model for secure code review, vulnerability triage,
security log analysis and remediation regression tests. Select models using
security-task evaluations and keep execution scoped to authorized systems
or isolated lab environments. Review generated findings and patches before use.
[Pentest Harness](https://github.com/jambuai/pentest-harness) is a companion
Jambu.ai research prototype; it is separate from the GPU runtime and optional.

![Security research workflow](../site/web/media/flow-security-research.svg)

#### Security tooling and research landscape

GPU for Agents manages inference infrastructure, not the security toolchain.
For authorized repositories and environments, established tools supply evidence
that an agent can help review, prioritize and remediate.

| External project | Security engineering use | Published interface |
| --- | --- | --- |
| [Semgrep](https://docs.semgrep.dev/) | Static analysis and AppSec findings | AppSec Platform [MCP documentation](https://semgrep.dev/blog/2026/semgrep-mcp-server/); requires appropriate account and permissions |
| [Trivy](https://trivy.dev/) | Infrastructure configuration and container security checks | CLI |
| [OSV-Scanner](https://google.github.io/osv-scanner/) | Known dependency vulnerabilities | CLI and Go library |
| [OpenSSF Scorecard](https://github.com/ossf/scorecard) | Evidence of software supply-chain security practices | CLI, structured results and CI integration |

**Agentic security research references:** Decepticon documents interfaces for
external coding agents. ARTEX is another published example of multi-agent
security research architecture; its original public project was discontinued
following reports of misuse ([Reuters, October 2026](https://www.reuters.com/world/china/chinese-developer-makes-artex-ai-agent-closed-source-after-korean-bank-hack-2026-10-09/)).
These are landscape references, not bundled or validated GPU4Agents integrations.

Evaluate model quality, tool permissions, scope enforcement and evidence
integrity independently. Independent inference does not grant authority to
act on a system or remove the need to review actions and findings.

## Run a GPU experiment with your coding agent

This mode keeps the agent's current model. GPU for Agents is available as a tool through the skill, MCP and CLI.

**Example:** compare two models against 50 test prompts using Claude Code, Codex,
Gemini CLI or Cursor. Once the agent integration is installed, ask:

```text
Compare Qwen 7B and Llama 8B on my 50 test prompts.
Find a suitable GPU and show me the price before renting.
Report the evaluation results and release the compute when finished.
```

The agent writes or runs your evaluation code and chooses the relevant metrics.
GPU for Agents provides the infrastructure tools for offer discovery,
provisioning, model endpoints, job execution and cleanup. The evaluation
method and results depend on your test set and the agent's implementation.

- [Agent integration](AGENTS.md)
- [Sizing and benchmarking](#sizing-and-observability)

**Media example:** extract the audio from your video files, transcribe with Whisper, return SRT subtitles and release the compute after the task. The agent prepares the files and calls the model endpoint.

## Serve a model

Choose a model and its supported task. Chat and vision-language models can
use vLLM; GGUF models can use llama.cpp; additional pipeline models can use the
Hugging Face server or a custom server. Applications connect to the documented
routes using their own client. Not every model exposes every route.

![GPU workload families](../site/web/media/flow-coding-agents.svg)

| Workload | Example models / tools | User-facing result |
| --- | --- | --- |
| Language and multimodal | Qwen, Llama, Qwen-VL, LLaVA | Coding, evaluations, document and image understanding |
| Image and video generation | FLUX, SDXL, Wan, HunyuanVideo | Storyboards, product images, generated clips, image-to-video |
| Audio and speech | Whisper, compatible TTS models | SRT/VTT subtitles, translated transcripts, narration |
| Detection, segmentation and tracking | YOLO, RT-DETR, SAM 2 | Object detection, masks, tracking and rotoscoping |
| Pose, depth and 3D | ViTPose, RTMPose, Depth Anything, TRELLIS | Keypoints, motion analysis, depth maps and 3D assets |
| Embeddings and retrieval | BGE, Sentence Transformers | Semantic search, RAG and document indexing |
| Rendering and processing | Blender, FFmpeg with CUDA | Rendering, transcoding and GPU batch processing |
| Training and general GPU compute | PyTorch, JAX, your CUDA code | Fine-tuning, simulations, benchmarks and custom computations |

![Example media production workflow](../site/web/media/flow-applications.svg)

The application or agent assembles the workflow from the stages it needs.
Video generation, pose estimation, tracking, segmentation and other specialized
pipelines can run as user-supplied jobs or as custom services when the built-in
routes do not cover the task. Bring any model or GPU program compatible with your selected environment. The
names in the diagram and table are examples, not a fixed model catalog. Model
selection, dependencies, licenses and available GPU memory determine what can run.

- [Serving contract](../SERVING.md)
- [Application integration](INTEGRATION.md)

## GPU jobs

A remote job runs your program, streams logs and makes output artifacts available
for retrieval. Use this for training, fine-tuning, rendering or batch processing.
Review the job setup, dependencies, timeout and output contract before starting.

- [Job contract](../JOBS.md)

## GPU queues

Use a queue when an application submits jobs repeatedly. The coordinator controls
the pool using the configured caps; an on-machine watchdog remains responsible
for individual-machine lifecycle limits. Explicitly authorize coordinator startup,
because it can rent multiple machines.

- [Queue configuration and operating model](../QUEUE.md)
- [Queue and output-store backends](QUEUE_BACKENDS.md)

## Sizing and observability

![Sizing and verification](../site/web/media/sizing.svg)

The recommendation considers model weights, context length, the requested number
of concurrent sequences, price and estimated decode throughput. The estimate is
not a measured request rate or guarantee of runtime fit. Hybrid models may need
additional state and headroom. Quantization can affect quality. Recent sizing support accounts for a hybrid model's full-attention KV layers and may report an FP8 or MTP path when supported by the model and GPU. Review trade-offs and confirm with actual workload measurements.

- `gpu recommend`: inspect available offers against your workload requirements.
- `gpu recommend --write`: explicitly review and apply recommended runtime overrides
  to an existing project manifest (a backup is retained).
- `gpu eta` and `gpu wait --ready`: follow a non-blocking setup.
- `gpu benchmark`: measure endpoint throughput on an already running model. This is
  opt-in and uses the paid instance.
- `gpu status` and `gpu dashboard`: inspect live state, serving load when reported,
  and provider/account information.
- `gpu policy sync`: reconcile edited lifecycle limits with a running machine.

[Model selection](CHOOSING_A_MODEL.md) · [Release history and new capabilities](../CHANGELOG.md)

## Operating responsibly

Set the project budget and maximum lifetime before renting. Keep provider keys
out of prompts and source code. Confirm that compute and retained storage are
released at the provider. Provider stop/destroy semantics differ, and the watchdog
and budget checks do not replace billing reconciliation or access control.

[Configuration](CONFIG.md) · [Lifecycle](LIFECYCLE.md) · [Operations reference](USAGE.md)

## Migrating from jambu-gpu

The package was called `jambu-gpu` until 0.4.1. The CLI and existing configuration
remain compatible (`jambu.yaml` and `gpu.yaml` both load). For pipx users:

```bash
pipx uninstall jambu-gpu
pipx install gpu4agents
```

Existing sweep timers keep working; see the [operations reference](USAGE.md) for
the current timer command.
