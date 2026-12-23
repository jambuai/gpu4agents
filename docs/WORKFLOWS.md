# Choose your workflow

GPU for Agents is a provider-neutral control plane for GPU workloads. Start with
the outcome you need, not the list of commands.

![Platform overview](../site/web/media/platform.svg)

## Install once

Follow [INSTALL.md](../INSTALL.md) to install the CLI and the optional agent
integration. Connect your own GPU provider in a terminal with `gpu login`.
Installation and offer discovery do not rent a machine. Review each workload's
configuration, price and limits before approving a rental.

## Run a GPU experiment with your coding agent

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

## Claude Code Standalone

This workflow uses the Claude Code client with a compatible independently hosted
chat model. It is distinct from using the GPU for Agents skill to provision
compute inside a normal coding-agent session.

A single local gateway can serve multiple projects on separate routes and adapt
the model protocol when needed. Provider-authenticated Claude sessions are a
separate service with their own credentials, quota and permissions. vLLM and llama.cpp are supported serving engines. The model must have
adequate tool-call support and context for the intended coding task. This is
not a claim of model parity, universal model compatibility or unrestricted
permissions.

The [Portuguese runbook](RUNBOOK.md) walks through the user-directed launch
sequence, installation, provider connection, sizing and shutdown. Use ordinary client permissions, review
changes and test the resulting code.

## Serve a model

Choose a model and its supported task. Chat and vision-language models can
use vLLM; GGUF models can use llama.cpp; additional pipeline models can use the
Hugging Face server or a custom server. Applications connect to the documented
routes using their own client. Not every model exposes every route.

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
