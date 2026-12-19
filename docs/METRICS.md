# grad-server metrics

The Rust server exposes Prometheus text at `/metrics`. Queue and worker snapshots are cached for up to five seconds. Use `max` to aggregate shared gauges across replicas. Job outcomes, claims and run phases are counted by the replica that wrote them: use `sum` for them. Workspace labels are opt-in. See [monitoring](SELF_HOSTING.md#monitoring) for configuration.

| Metric | Type | Labels | Description |
| --- | --- | --- | --- |
| `grad_http_request_duration_seconds_count` | counter | `method`, `route`, `status_class` | Completed requests. |
| `grad_http_request_duration_seconds_sum` | counter | `method`, `route`, `status_class` | Cumulative time serving requests. |
| `grad_build_info` | gauge | `version` | Always 1; the server version. |
| `grad_http_requests_in_flight` | gauge |  | HTTP requests being served. |
| `grad_http_requests_total` | counter | `method`, `route`, `status_class` | HTTP requests by route template, method and status class (`501`, a capability this server lacks by design, is its own class). |
| `grad_job_attempts_total` | counter | `kind` | Job attempts started (claims). |
| `grad_job_claim_latency_seconds` | histogram | `kind` | Time from creating a job to its first claim. |
| `grad_job_duration_seconds` | histogram | `kind`, `recipe_kind`, `status` | Time from creating a job to its terminal status, by kind, recipe and status. |
| `grad_job_failures_total` | counter | `kind`, `recipe_kind`, `error_code` | Jobs that ended failed, by kind, recipe and error code (attempts_exhausted, preemptions_exhausted, invalid_artifact, source_unavailable, job_error). |
| `grad_job_fair_share_wait_seconds` | gauge | `kind` | Longest wait of a job next in its workspace's fair share (the oldest claimable job of a workspace below its running cap), by kind (0 when none). |
| `grad_job_oldest_queued_age_seconds` | gauge | `kind` | Age of the oldest claimable queued job by kind (0 when none). |
| `grad_jobs` | gauge | `kind`, `status` | Open jobs by kind (including dataset and sync) and status (queued, blocked, waiting_for_compute, running, awaiting_outputs, awaiting_scores). |
| `grad_jobs_open` | gauge | `kind` | Claimable queued plus leased jobs by kind. KEDA counts import, sync and dataset work for import workers. |
| `grad_jobs_over_workspace_limit` | gauge | `kind` | Queued jobs that wait because their workspace is at its running cap (GRAD_MAX_RUNNING_PER_WORKSPACE_*), by kind; not counted in grad_jobs_open. |
| `grad_queue_limit_rejections_total` | counter | `kind` | Creates refused with 429 queue_limit (GRAD_MAX_QUEUED_PER_WORKSPACE), by the kind of job refused. |
| `grad_run_phase_duration_seconds` | histogram | `phase` | How long a run attempt spent in each phase: queued (waiting for a worker), starting (claim to the worker's first report), loading_model (data, weights and tokenization, until the first step), training, evaluating, checkpointing, uploading and completing. Observed when the phase ends: a claim ends `queued` (a resume starts it again), a worker's phase report ends the phase before it, so does a training step past the step of the last one, and completing, failing, cancelling or interrupting the attempt ends its last phase. The last phase of an attempt whose lease ran out is not observed: its worker stopped at an unknown time. |
| `grad_source_consecutive_failures` | gauge | `provider` | The most consecutive failed syncs of any source, by provider. |
| `grad_source_sync_lag_seconds` | gauge | `provider` | Longest time an active scheduled source has gone without a successful sync, by provider. |
| `grad_sources` | gauge | `provider` | Sources by provider. |
| `grad_sources_paused` | gauge | `provider` | Sources paused after repeated failed syncs, by provider. |
| `grad_usage_flush_lag_seconds` | gauge |  | Longest time a running attempt has gone without writing usage. |
| `grad_worker_gpu_memory_used_bytes` | gauge | `kind` | Sum of the GPU memory leased workers last reported. |
| `grad_worker_gpu_utilization_ratio` | gauge | `kind` | Mean GPU utilisation (0-1) leased workers last reported. |
| `grad_worker_phase` | gauge | `kind`, `phase` | Leased workers by the phase their last heartbeat reported. |
| `grad_worker_tokens_per_second` | gauge | `kind` | Sum of the tokens/s leased workers last reported. |
| `grad_workers_online` | gauge | `kind` | Workers seen in the last 60 seconds, by job kind. |
| `grad_workspace_jobs` | gauge | `workspace`, `kind`, `status` | Open jobs by workspace, kind and status (only with METRICS_WORKSPACE_LABEL=true). |
