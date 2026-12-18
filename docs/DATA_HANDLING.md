# Data Handling: Local Training, Traces, and Judges

Choose the execution path and endpoints before using a private dataset. Local training, a local Grad server, and a local rollout proxy have different data flows.

## Where training data goes

| Workflow | Where records go | Where results go |
| --- | --- | --- |
| `grad train --local --dataset ./train.jsonl ...` | The CLI reads the file and runs the trainer on this machine, without a Grad server or profile. | Run state, metrics, checkpoints, and the final artifact are written under `.grad/runs/<run_id>/`. |
| `grad local up`, then train through the `local` profile | Pushed/imported datasets go to the local Grad server and its configured storage; the worker reads them there. | The local server manages runs and artifacts. Its native data directory defaults to `~/.local/share/gradiated/local/native`, or `$XDG_DATA_HOME/gradiated/local/native` when `XDG_DATA_HOME` is set. |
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

For a self-hosted deployment without a Cloud gateway, configure the processes that plan and run evals, not a CLI or SDK client. The Grad server plans evals: it needs `GRAD_JUDGE_MODELS_JSON` and `GRAD_INFERENCE_BASE_URL`. Eval workers send the requests: they need the base URLs and API keys. With `grad local`, the server runs an embedded eval worker, so set everything on that one process. In Helm, set the worker endpoints with `evals.inferenceBaseUrl` and `evals.judgeBaseUrl` and the keys in the chart's secret; `GRAD_JUDGE_MODELS_JSON` goes in `api.env`.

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
