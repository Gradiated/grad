# grad-server metrics

The Rust server exposes Prometheus text at `/metrics`. A queue and worker snapshot is reused for five seconds after its refresh finishes, so its data can be older by the length of the refresh. A refresh that fails, or keeps running past its caller's wait (for `/metrics`, 80% of the timeout Prometheus sends in `X-Prometheus-Scrape-Timeout-Seconds`, at most 8 seconds; for `/metrics/queue`, 2 seconds, under KEDA's 3-second default), leaves `/metrics` and `/metrics/queue` serving the previous snapshot if it is under two minutes old. Its age gauges count on from when it was taken, as if no job had moved. Without one, `/metrics` leaves the snapshot out and still serves what the process counted, `grad_db_query_errors_total` among them, and `/metrics/queue` answers 503. Use `max` to aggregate shared gauges across replicas. Job outcomes and claims are counted by the replica that wrote them, checkpoints by the replica that registered them, and Postgres queries and object storage calls by the replica that made them: use `sum` for all of them. A missing object is not a storage failure, but a missing bucket is, except on a HEAD, which can't tell the two apart. `getStream` is timed until the object opens. A store error later in the read also counts as a failed `getStream`, unless the client cut the request short for the reader, which counts as cancelled. The store client's request timeout runs over the whole request, the reader's time away included, so that's a timeout where the reader was away for more than half of the timeout before the request's deadline, or any error after the reader stopped reading for longer than the timeout. A stream dropped after its first read and before its last byte counts as cancelled too. `listOlder` is one call per listing page on S3, and one per prefix walk on a storage directory, timed by the time spent waiting on it. A failure before any request, such as a storage directory that can't be opened, counts as an error without a duration sample. A put that fails on its own source file isn't the store's failure: it's timed only if it had already reached the store, and it counts as the store's failure only if an earlier attempt failed there. Its duration leaves out the server re-reading a file the store refused, to tell whose failure that was. Workspace labels are opt-in. See [monitoring](SELF_HOSTING.md#monitoring) for configuration.

| Metric | Type | Labels | Description |
| --- | --- | --- | --- |
| `grad_http_request_duration_seconds_count` | counter | `method`, `route`, `status_class` | Completed requests. |
| `grad_http_request_duration_seconds_sum` | counter | `method`, `route`, `status_class` | Cumulative time serving requests. |
| `grad_build_info` | gauge | `version` | Always 1; the server version. |
| `grad_checkpoints_total` | counter | `recipe_kind`, `reason` | Checkpoints registered, by recipe and reason (periodic, emergency). Only training runs' checkpoints count: interactive trainers' saved states don't, as in the TypeScript server. A checkpoint is `emergency` when the worker's registration metadata has `emergency: true` or `reason: "emergency"`; a retried registration is not counted again, nor is one refused because retention expired it at once. |
| `grad_http_errors_total` | counter | `code` | problem+json error responses by error code (queue_limit, lease_lost, auth_unavailable, ...). |
| `grad_db_query_duration_seconds` | histogram |  | Postgres query duration. |
| `grad_db_query_errors_total` | counter |  | Postgres queries that failed. |
| `grad_db_queries_cancelled_total` | counter |  | Postgres queries whose caller stopped waiting before they finished, left out of `grad_db_query_duration_seconds`. |
| `grad_http_requests_in_flight` | gauge |  | HTTP requests being served. |
| `grad_http_requests_total` | counter | `method`, `route`, `status_class` | HTTP requests by route template, method and status class (`501`, a capability this server lacks by design, is its own class). |
| `grad_job_attempts_total` | counter | `kind` | Job attempts started (claims), including a claim that ends its job before a worker gets it. |
| `grad_job_claim_latency_seconds` | histogram | `kind` | Time from a job becoming claimable (created, or unblocked or resumed before any claim) to its first claim. Only a job's first claim is timed: a run resumed after a claim isn't. A run's wait starts once its label eval completes, and an eval's once its client's outputs are in. Time a provider sync waits for its dataset's fold, time converting a legacy import's data and any retry back-off before the first claim count. |
| `grad_job_duration_seconds` | histogram | `kind`, `recipe_kind`, `status` | Time from creating a job to its terminal status, by kind, recipe and status. |
| `grad_job_failures_total` | counter | `kind`, `recipe_kind`, `error_code` | Jobs that ended failed, by kind, recipe and error code (attempts_exhausted, preemptions_exhausted, invalid_artifact, source_unavailable, job_error). |
| `grad_job_fair_share_wait_seconds` | gauge | `kind` | Longest wait of a job next in its workspace's fair share (the oldest claimable job of a workspace below its running cap), by kind (0 when none). |
| `grad_job_oldest_queued_age_seconds` | gauge | `kind` | Age of the oldest claimable queued job by kind (0 when none). |
| `grad_jobs` | gauge | `kind`, `status` | Open jobs by kind (including dataset and sync) and status (queued, blocked, waiting_for_compute, running, awaiting_outputs, awaiting_scores). |
| `grad_jobs_open` | gauge | `kind` | Claimable queued plus leased jobs by kind. KEDA counts import, sync and dataset work for import workers. |
| `grad_jobs_over_workspace_limit` | gauge | `kind` | Queued jobs that wait because their workspace is at its running cap (GRAD_MAX_RUNNING_PER_WORKSPACE_*), by kind; not counted in grad_jobs_open. |
| `grad_queued_gpu_memory_gb` | gauge | `kind` | Largest known minimum GPU memory in GB among train or trainer jobs that fit within each workspace’s available slots, oldest first. Includes retryable expired training leases. Zero means no job in those slots has a known positive requirement. This pool estimate assumes workers support all queued recipes and models. A specialized worker may skip an earlier job and claim a larger one. |
| `grad_queue_limit_rejections_total` | counter | `kind` | Creates refused with 429 queue_limit (GRAD_MAX_QUEUED_PER_WORKSPACE), by the kind of job refused. |
| `grad_source_consecutive_failures` | gauge | `provider` | The most consecutive failed syncs of any source, by provider. |
| `grad_source_sync_lag_seconds` | gauge | `provider` | Longest time an active scheduled source has gone without a successful sync, by provider. |
| `grad_sources` | gauge | `provider` | Sources by provider. |
| `grad_sources_paused` | gauge | `provider` | Sources paused after repeated failed syncs, by provider. |
| `grad_storage_operation_duration_seconds` | histogram | `op` | Object storage operation duration, by operation. |
| `grad_storage_operation_errors_total` | counter | `op` | Object storage operations that failed, by operation. |
| `grad_storage_operations_cancelled_total` | counter | `op` | Object storage operations whose caller stopped waiting, or held a read past the store client's request timeout, before they finished, by operation. They're left out of `grad_storage_operation_duration_seconds`, except a `getStream`, which is timed until the object opens and can be cancelled mid-read. |
| `grad_token_review_duration_seconds` | histogram |  | Kubernetes TokenReview call duration. |
| `grad_token_reviews_in_flight` | gauge |  | Kubernetes TokenReviews in flight on this replica. |
| `grad_token_reviews_total` | counter | `result` | Kubernetes TokenReviews, by result (authenticated, rejected, error, saturated: refused because 8 were in flight). |
| `grad_usage_flush_lag_seconds` | gauge |  | Longest time a running attempt has gone without writing usage. |
| `grad_worker_gpu_memory_used_bytes` | gauge | `kind` | Sum of the GPU memory leased workers last reported. |
| `grad_worker_gpu_utilization_ratio` | gauge | `kind` | Mean GPU utilisation (0-1) leased workers last reported. |
| `grad_worker_phase` | gauge | `kind`, `phase` | Leased workers by the phase their last heartbeat reported. |
| `grad_worker_tokens_per_second` | gauge | `kind` | Sum of the tokens/s leased workers last reported. |
| `grad_workers_online` | gauge | `kind` | Workers seen in the last 60 seconds, by job kind. |
| `grad_workspace_jobs` | gauge | `workspace`, `kind`, `status` | Open jobs by workspace, kind and status (only with METRICS_WORKSPACE_LABEL=true). |
