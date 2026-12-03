# `@gradiated/grad` (TypeScript)

TypeScript SDK for `grad`: push datasets, preview and launch fine-tuning runs, stream lifecycle events, evaluate models, download or upload verified artifacts, and drive interactive GPU trainers.

- **ESM with full TypeScript types**, Node 20+ (and erasable-syntax-only for Node 22+/24+ native type stripping).
- **Browser-safe** except file helpers (`importFile`, `download`, `Context.fromFile`) and config-file persistence, which load `node:fs` lazily.

```bash
npm install @gradiated/grad
grad login                        # OAuth 2.1 sign-in (PKCE / device code); SDK auto-refreshes tokens
# or for a local dev stack:
grad local up --dev-models        # local stack with tiny CPU test models (brew install gradiated/tap/grad)
export GRADIATED_PROFILE=local    # or set GRADIATED_BASE_URL + GRADIATED_API_KEY (or GRAD_API_KEY)
```

## Quickstart

```ts
import { Grad, recipes } from "@gradiated/grad";

const grad = new Grad(); // resolves GRADIATED_PROFILE, env vars, or `grad login`
const dataset = await grad.datasets.push("sql-quickstart", [
  { messages: [{ role: "user", content: "Count active users." }, { role: "assistant", content: "SELECT count(*) FROM users WHERE active;" }] },
  { messages: [{ role: "user", content: "Revenue by plan." }, { role: "assistant", content: "SELECT plan, sum(amount_usd) FROM invoices GROUP BY plan;" }] },
]);
const recipe = recipes.sft({ model: "test/tiny-qwen3" }); // CPU dev model; on GPUs use e.g. "qwen/qwen3-8b"
console.log(await grad.runs.plan({ dataset, name: "sql-helper", recipe })); // $0 preview: defaults, warnings, cost
const run = await grad.runs.create({ dataset, name: "sql-helper", recipe, maxCostUsd: 5 }).wait();
console.log(run.status, run.artifactId); // completed sql-helper@2026-11-28-1
await run.download("./sql-helper.grad.tar.gz"); // SHA-256-verified bundle
```

Pass `{ extract: true }` to write a verified PEFT adapter directory (`adapter_config.json`, `adapter_model.safetensors`) ready for `vllm serve --enable-lora`:

```ts
await run.download("./sql-helper", { extract: true });
```

Upload local weights or import from Hugging Face:

```ts
const artifact = await grad.artifacts.upload("./my-lora", { base: "qwen/qwen3-8b" }).wait();
const hfArtifact = await grad.artifacts.fromHf("hf://acme/support-lora@main", { base: "qwen/qwen3-8b" }).wait();
```

## Integrations and sources

Connect a provider once as an integration, then sync its traces into datasets (or use it for HF imports and training loggers). Credentials are write-only:

```ts
const lf = await grad.integrations.create({
  provider: "langfuse",
  credentials: { publicKey: process.env.LANGFUSE_PUBLIC_KEY!, secretKey: process.env.LANGFUSE_SECRET_KEY! },
});
await lf.test(); // lf.status: "ok" | "failing"

const dataset = await grad.datasets.get("support-prod");
await dataset.addSource({ integration: lf, filters: { tags: ["prod"], has_feedback: true }, schedule: "*/15 * * * *" });

// Rotating credentials resumes every paused source that uses the integration.
await grad.integrations.update("langfuse", { credentials: { secretKey: process.env.LANGFUSE_SECRET_KEY! } });
```

`integration` is optional when the workspace has exactly one integration of that provider. Deleting an integration that is in use fails with a `ConflictError` whose `usedBy` lists the sources, imports and runs.

## Following a run

Stream typed lifecycle events with automatic `Last-Event-ID` reconnects (ends after `completed`), or pass callbacks to `run.wait()`:

```ts
for await (const ev of grad.runs.events(run.id, { follow: true })) {
  if (ev.type === "phase") console.log(ev.phase, ev.workersOnline ?? "");
  else if (ev.type === "metric") console.log(ev.step, ev.metric?.loss);
  else if (ev.type === "attempt") console.log(ev.message);
}

await run.wait({
  onEvent: (ev) => console.log(ev.type, ev.seq),
  onStatus: (status, current) => console.log(status, current.phase),
});
```

## API overview

| Area | Methods |
| --- | --- |
| Datasets | `grad.datasets.create/get/list/count/push/records/render/fromHf/fromBenchmark/score/filter`, `dataset.importFile(path).wait()` |
| Integrations & sources | `grad.integrations.create/get/list/update/test/delete`, `integration.test()`, `dataset.addSource({ integration })`, `grad.sources.create/get/list/update/sync/delete` |
| Runs & checkpoints | `grad.runs.plan/create/get/list/counts/cancel/resume`, `run.wait()`, `run.events()`, `run.metrics()`, `run.checkpoints()`, `grad.checkpoints.get/update/promote` |
| Recipes | `recipes.sft/dpo/router/decisionModel/cartridge/embedding/distill/rewardModel`, `rollouts`, `adapters`, `splits`, `Context` |
| Artifacts | `grad.artifacts.get/list/stream/downloadUrl/upload/fromHf/listImports/getImport/waitImport`, `artifact.download(dest)` |
| Evals | `grad.evals.plan/create/get/list/cancel/results/failures`, `ev.wait()`, `ev.summaryTable()`, `(await ev.failures()).toDataset(name)`; `Rubric`, `Scorer`, `Judge`, `validators` |
| Trainers & samplers | `grad.trainers.create/resume/get/list/close`, `grad.openSampler(...)`, `trainer.forwardBackward/forward/optimStep/sample/sampleStream/snapshot/saveState/export/render/close` (supports `await using`), `Datum.fromSample`, `losses`, `optim.adamW` |
| Usage, keys, models | `grad.usage.summary/list`, `grad.keys.create/get/list/revoke`, `grad.models.list/get` (`pricePerMillionTokens` / `pricePerMillionTokensUsd`) |
| Low-level API | `grad.api` (one typed method per OpenAPI operation) |

List calls return a `Paginator`: `await` it for the first page, iterate with `for await`, or collect with `.all()`.

## Interactive trainers

Drive a LoRA on a GPU op by op ([docs/TRAINER_API.md](../../docs/TRAINER_API.md)). Every op returns an `OpFuture` immediately (`PromiseLike`, so `await fb` or `await fb.result()` both work) and executes strictly in `seq` order. Both `Trainer` and `SamplingClient` implement `Symbol.asyncDispose` for `await using`:

```ts
import { Datum, Grad, optim } from "@gradiated/grad";

const grad = new Grad();
await using trainer = await grad.trainers.create({ model: "qwen/qwen3-8b", maxCostUsd: 20 });
const chat = { messages: [{ role: "user", content: "Hi" }, { role: "assistant", content: "Hello!" }] } as const;
const fb = trainer.forwardBackward([chat]); // default: cross-entropy on the assistant turn
trainer.optimStep(optim.adamW({ lr: 5e-4 }));
console.log((await fb.result()).loss);

const sampled = await trainer.sample([{ messages: [{ role: "user", content: "Hi" }] }], { maxTokens: 64 }).result();
const sample = sampled.samples[0]!; // flattened across prompts; tokens: Int32Array, logprobs: Float32Array
trainer.forwardBackward([Datum.fromSample(sampled.results[0]!, sample)]);

const { checkpoint } = await trainer.saveState().result(); // bound Checkpoint (.update(), .promote())
const { artifact } = await trainer.export({ name: "my-lora" }).result();
console.log(checkpoint.id, artifact.ref);
// Block exit calls trainer.close() automatically (or call await trainer.close({ timeoutMs: 60_000 }) explicitly).
```

- **RL & snapshots:** `losses.ppo`, `losses.stableReinforce`, `losses.importanceSampling`, `losses.cispo`, `losses.dro`, `losses.linear`, and `trainer.snapshot()` for frozen concurrent sampling (see [docs/TRAINER_API.md](../../docs/TRAINER_API.md) for a multi-turn `continue` loop).
- **Decoupled sampling & streaming:** use `await using sampler = await grad.openSampler({ model: "qwen/qwen3-8b", maxCostUsd: 10 })` for sample-only sessions with adapter hot-swap (`weights` accepts `"current"`, `"base"`, `"initial"`, `"checkpoint:<id>"`, `"artifact:<id>"`, or `Checkpoint`, `Artifact`, `SaveStateOutput`, and `ExportOutput` objects directly), and `for await (const delta of trainer.sampleStream(...))` for live token streaming (reconnects with `Last-Event-ID`, settles `.result()` on `done`, and throws `TrainerOpError` on SSE `error` events).
- **Custom gradients:** PyTorch `CustomLoss` is Python-only; in TypeScript, pass your per-token gradients as `coefficients` with `losses.linear()`.

## Routing with a published router

A router trained with `recipes.router()` and published on Gradiated Cloud tells you which model to call; you call it with your own client, keys and billing:

```ts
const router = grad.router("acme/support-router", { fallback: "openai/gpt-5.5" }); // no network call
const pick = await router.select(messages); // 300 ms default timeout
const resp = await openai.chat.completions.create({ model: pick.model, messages });
```

`select(messages, { candidates, timeoutMs, strict })` returns `{ model, confidence, probabilities, decisionId, routerVersion, fallback }`. `candidates` restricts one call to some of the trained candidates (for example while a provider is down). Without `candidates`, the trained candidates come from the router's metadata, which loads in the background under its own 5-second budget, never inside `select`'s timeout. It is refreshed every 5 minutes while the cached copy keeps serving, and re-read after the router rejects a request. Until the first load finishes, `select` falls back. Requests then name the exact version whose candidates are offered (`org/name/<version>`). **Pass `candidates` to the handle for a single round trip per call and no metadata reads.** It never raises on a router failure (timeout, busy, unknown candidate, a server that isn't Cloud): it returns the fallback with `fallback` set and logs a warning, unless you ask for strict mode. Probabilities are each candidate's calibrated success probability, independent of each other (not a distribution). To join decisions to the traces your observability tool records, put the decision ID and router version in your LLM call's metadata; it's optional. Routers are served on Gradiated Cloud only; self-hosted, load the bundle with `RouterPolicy` and the reference loader in [docs/ARTIFACT_FORMATS.md](https://github.com/Gradiated/grad/blob/main/docs/ARTIFACT_FORMATS.md#router_bundle).

## Configuration, OAuth 2.1, retries, and errors

Configuration resolves in the standard order: constructor options (`new Grad({ baseURL, apiKey, profile, timeoutMs, maxRetries })`) → selected profile `api_key` (`profile` / `GRADIATED_PROFILE`) → `GRADIATED_API_KEY` / `GRAD_API_KEY` and `GRADIATED_BASE_URL` → profile `api_key` or OAuth `access_token` from `grad login` (`~/.config/gradiated/config.json`, bound to the profile's `base_url`) → `https://api.gradiated.com`. Every method accepts `{ signal }` (`AbortSignal`).

Profiles created by `grad login` refresh expiring OAuth 2.1 access tokens automatically (within 60 s of expiry or on `401`), deduplicate concurrent refreshes, and atomically persist rotated refresh tokens with `0600` permissions while preserving unrelated config entries.

Requests default to a 60 s per-attempt timeout (downloads and SSE streams use an idle timeout) and retry twice on `408`/`429`/`5xx` with jittered backoff honoring `Retry-After`. Every `POST` reuses one `Idempotency-Key` across retries (or `{ idempotencyKey }` on creates). Redirects leaving the API origin are refused.

Every error extends `GradError` (`status`, `code`, `requestId`):
`BadRequestError`, `AuthenticationError`, `PermissionDeniedError`, `NotFoundError`, `ConflictError`, `ValidationError` (`fieldErrors`), `RateLimitError`, `QueueLimitError` (429 `queue_limit`, never retried), `FeatureUnavailableError`, `InferenceUnavailableError`, `ServerError`, `RunFailedError`, `EvalFailedError`, `ImportFailedError`, `ArtifactImportFailedError`, `WaitTimeoutError`, `TrainerOpError`, and `PaginationLoopError`.
