# Research and market evidence

**Last reviewed:** 2026-12-24

Jambu.ai Applied Intelligence Lab maintains this register to inform GPU for Agents' design and evaluation. Its scope is GPU infrastructure for agent workloads: model serving, provisioning, heterogeneous compute, readiness, and lifecycle cost.

External results are evidence about the systems studied, not measurements, endorsements or supported-feature claims for GPU4Agents.

## Scientific publications

| Publication | Date / evidence | Finding | Relevance and limits |
| --- | --- | --- | --- |
| Yang et al., [SkyPilot: An Intercloud Broker for Sky Computing](https://www.usenix.org/conference/nsdi23/presentation/yang-zongheng) | Apr 2023 · NSDI, peer-reviewed | Evaluates an intercloud broker that abstracts heterogeneous clouds and enables workload placement across them. | Compare provider abstraction and placement decisions. Its evaluated cloud coverage and migration behavior do not establish GPU4Agents' provider capabilities. |
| Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) | Sep 2023 · research paper | vLLM uses paged KV-cache allocation and sharing to reduce memory waste during serving. | Motivates context- and concurrency-aware GPU sizing; throughput and memory requirements depend on model, hardware and runtime settings. |
| Fu et al., [ServerlessLLM: Low-Latency Serverless Inference for Large Language Models](https://www.usenix.org/conference/osdi24/presentation/fu) | Jul 2024 · OSDI, peer-reviewed | Local checkpoint storage, optimized loading and locality-aware scheduling reduce startup latency in the evaluated system. | Measure readiness separately from inference; cache locality can outweigh nominal GPU speed. Its storage hierarchy differs from on-demand rented machines. |
| Zhong et al., [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | Jul 2024 · OSDI, peer-reviewed | Separating prefill from decoding reduces interference and enables phase-specific resource allocation for latency targets. | Measure time to first token and output-token latency independently. Distributed serving is the paper's architecture, not a GPU4Agents feature claim. |
| Zheng et al., [SGLang: Efficient Execution of Structured Language Model Programs](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html) | Dec 2024 · NeurIPS, peer-reviewed | Prefix-cache reuse and optimized structured generation accelerate multi-call language model programs in the authors' experiments. | Agent workloads need evaluations beyond isolated prompts. Results are runtime- and workload-specific; no built-in SGLang integration is implied. |
| Chang et al., [From LLM Inference to Agentic Workloads: Characterization and Implications for Serving Systems](https://arxiv.org/abs/2608.15127) | Aug 2026 · preprint | AgentSysBench finds heterogeneous resource requirements, periods of inactivity and substantial non-LLM latency in the studied agent applications. | Evaluate completed workflows and idle/active transitions, not just model tokens per second. Findings are from the authors' sampled applications and are not independently validated for GPU4Agents. |

## Industry evidence

| Source | Date / evidence | Observation | Relevance and limits |
| --- | --- | --- | --- |
| Hugging Face, [Inference Providers](https://huggingface.co/blog/inference-providers) | Jan 2025 · product announcement | A common inference API gives applications access to models served by different providers. | A useful comparison for managed inference; renting GPUs in one's own account and running custom jobs are different operating models. |
| NVIDIA, [NVIDIA Dynamo](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/) | Mar 2025 · vendor technical announcement | Its serving architecture addresses resource allocation, KV-cache reuse and distributed inference. | Relevant to latency and utilization trade-offs; vendor-specific results and infrastructure requirements are not transferable benchmarks. |
| MLCommons, [MLPerf Inference v6.0](https://mlcommons.org/2026/04/mlperf-inference-v6-0-results/) | Apr 2026 · industry benchmark release | Expands the inference suite with open-weight reasoning models and an edge object-detection task. | Use workload-specific quality and latency targets instead of treating GPU memory or peak FLOPS as sufficient selection criteria. Hardware benchmark scores exclude the full rental lifecycle. |
| MLCommons, [MLPerf Inference v6.1](https://mlcommons.org/2026/09/mlperf-inference-v6.1-results/) | Sep 2026 · industry benchmark release | Introduces an agentic inference test alongside other workload updates. | Supports multi-turn, end-to-end comparisons. MLPerf system results do not include GPU4Agents provisioning, orchestration or provider charges. |

## Project measurements

The [weight-fetch benchmark](../benchmarks/fetch-rate/README.md) records measured model download rates on two rented hosts, including the download methods used by vLLM and llama.cpp. These results are specific to the tested hosts, network links, files and software versions.

## Evaluation questions

These are testable questions, not published GPU4Agents performance results.

| Question | Comparisons | Metrics |
| --- | --- | --- |
| Does workload-aware placement reduce the cost of completing an agent task? | Eligible offers with the same model, precision, context and concurrency; price-only versus workload-aware selection. | Time to ready, completed tasks, billed GPU and storage cost, cost per successful task. |
| When does retaining a warm GPU beat releasing and reprovisioning it? | Repeated burst/idle schedules; always-on versus lifecycle policy with identical workload and budget. | Warm and cold latency, time billed idle, missed deadlines, total cost, cleanup outcomes. |
| Are standalone coding sessions viable on a chosen model and GPU? | Same task suite and compatible runtime, with different model/GPU configurations; match quality criteria before cost comparisons. | Task success, tool-call validity, time to first token, inter-token latency, end-to-end elapsed time and cost. |
| How far can the same infrastructure support non-language workloads? | Representative transcription, computer-vision and video jobs using fixed inputs and output-quality criteria; compare direct provider execution with managed jobs. | Provisioning and transfer overhead, job completion, output validity, retries, artifact retrieval and cost per output. |

Publish the model revision, runtime configuration, hardware, provider, region, repetition count, workload, warm/cold state, cost assumptions and dispersion alongside results. Include unsuccessful and interrupted runs; compare equivalent output quality and report network/storage charges separately where available. Use sanitized inputs and remove credentials and provider-specific identifiers from published artifacts.

## Maintaining the register

Submit an update through a focused PR with the original source, publication date, evidence type, a concise verified observation, its relevance and a limitation. Record contrary findings as well as positive results. Keep external findings separate from reproducible repository measurements and update the review date when entries are reviewed. Update the README's research link only when the register moves; avoid duplicating the full literature table there.
