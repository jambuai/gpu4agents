# Architecture

GPU for Agents is a provider-neutral GPU control plane. It manages compute in the
user's connected provider account, while the application or agent determines
what to execute.

![Platform architecture](../site/web/media/platform.svg)

## Interfaces and responsibilities

| Component | Responsibility | Source |
| --- | --- | --- |
| CLI and agent integration | Project configuration, structured output, skills and MCP tools | [CLI](../gpu4agents/cli/) · [Agent](../gpu4agents/agent/) |
| Core engine | Offer selection, setup, reconciliation, state, health and workload operations | [Engine](../gpu4agents/core/engine.py) |
| Provider adapters | Provider-specific discovery, machine operations and capabilities | [Providers](../gpu4agents/providers/) |
| Model runtimes | vLLM, llama.cpp and deployed services; runtime-specific startup configuration | [Runtime](../gpu4agents/runtime/) |
| On-instance watchdog | Activity, health, lifecycle decisions and workload coordination | [Watchdog](../gpu4agents/watchdog/) |
| Local gateway | Project-scoped model routing and protocol adaptation | [Gateway](../gpu4agents/gateway/) |
| Job queues | Bounded GPU pools, scheduling, retries, output verification and accounting | [Queue](../gpu4agents/queue/) |

Provider-specific behavior is expressed through the adapter contract and
capabilities rather than branching on provider names in the core.
See [provider contract](../PROVIDERS.md) and [contributing](../CONTRIBUTING.md).

## Control and data planes

**Control plane:** the CLI or MCP client reads project configuration, discovers
offers, provisions resources using the selected provider, follows readiness,
and reconciles lifecycle state. The watchdog applies the configured policy on
the GPU instance using observed activity and workload state.

**Data plane:** application clients send inference requests to the configured
model endpoint. Claude Code Standalone uses the local project gateway when
protocol adaptation is required. Remote jobs run user-supplied programs on the
GPU instance and make output artifacts available for retrieval.

The local gateway does not replace the provider API or the on-instance watchdog.
GPU provisioning and inference routing are separate responsibilities.

- [Application integration](INTEGRATION.md)
- [Claude Code Standalone](CLAUDE_CODE.md)
- [Serving contract](../SERVING.md)
- [Remote jobs](../JOBS.md)

## Lifecycle and queues

The lifecycle policy is evaluated using configured budget and lifetime limits,
observed activity, health and active workload state. Provider stop and destroy
semantics vary; retained storage and billing require reconciliation.

Queues use their configured limits to coordinate a bounded pool of GPUs and
retry eligible jobs. Output verification and the output-store/backend contracts
are documented separately from provider machine operations.

- [Lifecycle reference](LIFECYCLE.md)
- [Queue contract](../QUEUE.md)
- [Queue backends](QUEUE_BACKENDS.md)

## Verification and performance

Use the [acceptance criteria](ACCEPTANCE.md) to locate implementation and tests
for documented behavior. The [contribution guide](../CONTRIBUTING.md) describes
the development and testing workflow. The [weight-fetch benchmark](../benchmarks/fetch-rate/README.md)
records dated hardware measurements and a reproducible procedure; results vary
with the model, runtime, network and provider.

For a detailed visual walkthrough, see the
[documentation website](https://gpu4agents.jambu.ai/docs/#architecture).
