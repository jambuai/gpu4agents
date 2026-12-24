# Event and queue MCP reference

## Event vocabulary

The event stream records provisioning, workload activity, lifecycle changes, queue coordination and output delivery. See [Lifecycle](LIFECYCLE.md) and [Queues](../QUEUE.md) for operational semantics.

| Group | Events |
| --- | --- |
| Rent and boot | `provision_requested` `budget_rejected` `instance_created` `host_failed` `runtime_starting` `weights_fetch_started` `weights_fetch_ended` `runtime_ready` `park_restart_failed` `setup_failed` `cleanup_performed` |
| Work | `workload_started` `workload_finished` `job_submitted` `job_finished` `job_outputs_pulled` `job_outputs_kept` |
| Lifecycle | `instance_idle` `instance_locked` `instance_unlocked` `lifecycle_guard_triggered` `instance_stopped` `instance_started` `instance_destroyed` `instance_adopted` `state_reconciled` `policy_synced` |
| Watchdog | `watchdog_started` `watchdog_identified` `session_started` `runtime_exited` `guard_retry` `guard_reissue` `activity_probe_error` |
| Queue: coordinator and pool | `coordinator_started` `coordinator_lease_acquired` `coordinator_lease_lost` `coordinator_stopped` `pool_machine_requested` `pool_machine_ready` `pool_machine_unhealthy` `pool_machine_unresponsive` `pool_machine_gone` `pool_machine_retired` `pool_deadline_extended` `pool_scale_decision` `pool_cap_blocked` |
| Queue: jobs | `queue_job_submitted` `queue_job_claimed` `queue_job_started` `queue_job_succeeded` `queue_job_failed` `queue_job_retried` `queue_job_dead` `queue_lease_expired` `queue_stale_write_refused` `queue_preflight_rejected` `queue_control` |
| Queue: outputs and audit | `queue_outputs_stored` `queue_outputs_delivery_failed` `queue_outputs_lost` `queue_invariant_violated` |
| Errors and sweep | `provider_error` `watchdog_error` `sweep_action` (in `~/.gpu/logs/events.jsonl`) |

## Queue MCP tools

Enable the local MCP server using the [agent integration guide](AGENTS.md). Queue submission does not rent a GPU; the independently started coordinator processes submitted jobs.

| Tool | Behavior |
| --- | --- |
| `gpu_queue_submit` | Submit a job directory and return a job ID without starting a coordinator. |
| `gpu_queue_status` | Inspect job status, attempts, queue state and pool costs. |
| `gpu_queue_cancel` | Request cancellation of a job. |
| `gpu_queue_pull` | Download verified outputs for a completed job. |
| `gpu_queue_control` | Pause, resume or drain the queue. Immediate draining requires confirmation and user approval. |

See the [queue contract](../QUEUE.md) for the coordinator, retries, delivery guarantees, and controls.
