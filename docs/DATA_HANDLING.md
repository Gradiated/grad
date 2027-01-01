# Data Handling: Local Training, Traces, and Judges

Choose the execution path and endpoints before using a private dataset. Local training, a local Grad server, and a local rollout proxy have different data flows.

## Where training data goes

| Workflow | Where records go | Where results go |
| --- | --- | --- |
| `grad train --local --dataset ./train.jsonl ...` | The CLI reads the file and runs the trainer on this machine, without a Grad server or profile. | Run state, metrics, checkpoints, and the final artifact are written under `.grad/runs/<run_id>/`. |
| Train through the `local` profile | Uploaded records go to the local workspace. The trainer reads a pinned dataset version. | SQLite and local files under `$XDG_DATA_HOME/gradiated/local/workspace` (default `~/.local/share/gradiated/local/workspace`) hold records, run history and artifacts. |
| Train through a self-hosted or Cloud profile | Dataset push/import uploads records to the selected Grad deployment and its storage. | The selected deployment manages runs and artifacts; its workers process the data. |

`--local` is the visible alias for `--direct`. It does not mean "submit a run to the local profile". Conversely, a normal `grad train` command uses the selected server profile; being run from your laptop does not make it local training.

Direct training can still use the network to install its runtime and download base models. An `hf://` dataset is fetched from Hugging Face. Exporting a local artifact to disk is different from explicitly publishing it to a Hub repository. Plan for those downloads and publishing steps separately from dataset upload.

Check the profile used by server-backed commands, especially if you also use Cloud:

```bash
export GRADIATED_PROFILE=local
grad doctor
```

See [Self-Hosting](SELF_HOSTING.md) for local storage, backups, reset behavior, and deployment configuration.

## Trace capture is a separate data flow

The [rollout proxy and BYO eval helpers](BYO_EVALS.md) capture model interactions as trajectories. Those records can contain prompts, model responses, tool calls, and tool results. Treat the trace contents as application data, even when provider API-key headers are not written to the trace.

- `grad proxy --out ./trajectories.jsonl` writes captured trajectories to that local file. Requests still go to the model endpoints selected by the proxy's routing configuration; a loopback proxy does not make a remote model local.
- BYO eval reports can be saved locally. Passing `uploadDataset` / `upload_dataset` with a Grad client uploads trajectories to that client's selected Grad server.
- [Environment evals](ENVIRONMENTS.md) execute environment and tool code on the caller's machine, but send finished trajectories to Grad. Server-side judge rubric items can then send their grading inputs to a model endpoint.
- [Integration sources](INTEGRATIONS.md) explicitly pull provider traces into a Grad dataset. Check the integration host, destination deployment, filters, and schedule before enabling a source.

Remove application secrets from messages and tool results before recording or uploading them. Disabling anonymous CLI telemetry does not disable these explicit capture, inference, import, or upload paths.

[CLI telemetry](TELEMETRY.md) is separate: it records allowlisted command metadata, not dataset contents or prompts. To disable it:

```bash
grad telemetry disable
```

## Use a private judge endpoint when self-hosting

Judge rubric items send the grading criteria, conversation, response, and reference answer when present to an OpenAI-compatible chat-completions endpoint. Multimodal inputs can also be included when the judge supports them. Select an endpoint approved to receive that data.

For a self-hosted deployment without a Cloud gateway, configure the processes that plan and run evals, not a CLI or SDK client. The Grad server plans evals: it needs `GRAD_JUDGE_MODELS_JSON` and `GRAD_INFERENCE_BASE_URL`. Eval workers send the requests: they need the base URLs and API keys. In Helm, set the worker endpoints with `evals.inferenceBaseUrl` and `evals.judgeBaseUrl` and the keys in the chart's secret; `GRAD_JUDGE_MODELS_JSON` goes in `api.env`.

For example, use one internal endpoint for model outputs and another for grading:

```bash
export GRAD_INFERENCE_BASE_URL="http://inference.internal:8000/v1"
export GRAD_JUDGE_BASE_URL="http://judge.internal:8000/v1"
export GRAD_JUDGE_MODELS_JSON='[{"id":"private-judge","price_per_million_tokens_usd":0}]'
```

Replace the URLs and judge ID with the services and model name you actually serve. Use the same ID in the rubric's `model`. Grad lowercases model IDs and sends the lowercased ID to the endpoint, so use a lowercase ID and make the endpoint serve that exact name (for example with vLLM's `--served-model-name`). Restart the affected server/worker processes with the new configuration. The example's price is a self-hosted accounting value, not a statement about a provider's charges.

Supply `GRAD_INFERENCE_API_KEY` and `GRAD_JUDGE_API_KEY` to the eval workers through your deployment's secret configuration if the endpoints require authentication. Keep them off API pods. With an explicit `GRAD_JUDGE_BASE_URL`, judge requests use `GRAD_JUDGE_API_KEY`; the inference key is not reused automatically.

If `GRAD_JUDGE_BASE_URL` is omitted, judge requests fall back to `GRAD_INFERENCE_BASE_URL` and use its inference key. Setting `GRAD_CLOUD_GATEWAY_URL` takes precedence over both endpoint settings, so this example does not redirect Cloud-managed judge traffic. With `BILLING_MODE=cloud`, the server refuses to start if either endpoint setting is present. Setting environment variables on a client also cannot change a hosted server's routing.

Confirm the chosen model exists at the private endpoint and inspect its access logs with a small, non-sensitive evaluation before submitting private records. Regex, validator, and code scorers do not need an LLM judge endpoint. For deployment settings and model catalogs, see [Self-Hosting](SELF_HOSTING.md).

## Server access evidence

The native HTTP server writes a structured `training_access` event to stderr
after handling an authenticated request for dataset records, a rendered
preview, export creation or retrieval, media, an artifact grant or stream,
checkpoint downloads, run examples, trainer sessions and trajectories,
evaluation outputs, results or failures. Configure the deployment's log
collector to retain these events.
Each request event includes a UTC timestamp, operation, status, HEAD flag and
the available request, workspace, user or API key UUIDs. Its `level` is
`warn` for 4xx responses, `error` for 5xx and `info` otherwise. The key ID is a public
identifier. Dataset names, file paths, URLs, credentials, request and response
bodies, and unrecognized identifiers are omitted. Cloud UUIDs are preserved.
For self-hosted non-UUID workspace IDs
and public key IDs the server emits stable UUIDv8 aliases derived from the
first 16 bytes of SHA-256 over `grad-audit:workspace:<id>` or
`grad-audit:key:<id>` with the UUID version and variant bits set.
Aliases are installation-local leads. The same local ID on another server
can produce the same alias. Never use an API key secret for this lookup.
Treat request IDs as caller-controlled correlation hints.

`scoped_workspace_id` identifies the authenticated workspace even on an
authorization denial. Only nonempty successful pages of records, previews,
examples, trajectories or evaluation data
carry a `returned_workspace_id` and positive `returned_rows`. Empty pages,
HEAD requests and failures do not establish that any record was returned.
A successful grant or export request does not prove that the file was read.
For streams, status describes response setup. Check object-store access logs
separately for downloads. These events do not cover direct SQL, worker reads,
unauthenticated requests or later redemption of a download link.

No-auth mode skips these events. A separate thread writes audit metadata
to stderr. Only metadata enters the 4,096-event queue. Slow log collection
does not hold response bodies or impose request admission limits. If the
queue fills or a write fails, `grad_access_audit_lost_total` increments
and the next successful record reports the gap in `suppressed_events`.
The server starts the writer before accepting requests. Graceful shutdown
waits up to five seconds for events queued before the drain marker. If
losses remain, the writer attempts a `training_access` warning with operation
`audit.gap` and the count. It omits request, workspace, status and HEAD fields.
After a partial write, the writer must end the damaged line before it can
report a gap. If draining fails, the standalone server returns a failure
status and skips its usual stderr error message. Other server diagnostics
can still block on stderr. A forced exit or requests still running after
the listener shutdown deadline can leave gaps. A successful write cannot
guarantee collector delivery.
