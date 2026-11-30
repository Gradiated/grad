# `@gradiated/grad` (TypeScript)

TypeScript SDK for `grad`: push datasets, preview and launch fine-tuning runs, stream lifecycle events, evaluate models, download or upload verified artifacts, and drive interactive GPU trainers.

- **ESM with full TypeScript types**, Node 20+.
- **Browser-safe** except file helpers (`importFile`, `download`, `Context.fromFile`), which load `node:fs` lazily.

```bash
npm install @gradiated/grad
grad local up --dev-models        # local stack with tiny CPU test models (brew install gradiated/tap/grad)
export GRADIATED_PROFILE=local    # or run `grad login` / set GRADIATED_BASE_URL + GRADIATED_API_KEY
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
| Sources & secrets | `grad.sources.create/get/list/update/sync/delete`, `grad.secrets.set/get/list/delete` |
| Runs & checkpoints | `grad.runs.plan/create/get/list/counts/cancel/resume`, `run.wait()`, `run.events()`, `run.metrics()`, `run.checkpoints()`, `grad.checkpoints.get/update/promote` |
| Recipes | `recipes.sft/dpo/router/decisionModel/cartridge/embedding/distill/rewardModel`, `rollouts`, `adapters`, `splits`, `Context` |
| Artifacts | `grad.artifacts.get/list/stream/downloadUrl/upload/fromHf/listImports/getImport/waitImport`, `artifact.download(dest)` |
| Evals | `grad.evals.plan/create/get/list/cancel/results/failures`, `ev.wait()`, `ev.summaryTable()`, `(await ev.failures()).toDataset(name)`; `Rubric`, `Scorer`, `Judge`, `validators` |
| Trainers & samplers | `grad.trainers.create/resume/get/list/close`, `grad.openSampler(...)`, `trainer.forwardBackward/forward/optimStep/sample/sampleStream/snapshot/saveState/export/render/close`, `Datum.fromSample`, `losses`, `optim.adamW` |
| Usage, keys, models | `grad.usage.summary/list`, `grad.keys.create/get/list/revoke`, `grad.models.list/get` |
| Low-level API | `grad.api` (one typed method per OpenAPI operation) |

List calls return a `Paginator`: `await` it for the first page, iterate with `for await`, or collect with `.all()`.

## Interactive trainers

Drive a LoRA on a GPU op by op ([docs/TRAINER_API.md](../../docs/TRAINER_API.md)). Every op returns an `OpFuture` immediately (`PromiseLike`, so `await fb` or `await fb.result()` both work) and executes strictly in `seq` order:

```ts
import { Datum, Grad, optim } from "@gradiated/grad";

const grad = new Grad();
const trainer = await grad.trainers.create({ model: "qwen/qwen3-8b", maxCostUsd: 20 });
try {
  const chat = { messages: [{ role: "user", content: "Hi" }, { role: "assistant", content: "Hello!" }] } as const;
  const fb = trainer.forwardBackward([chat]); // default: cross-entropy on the assistant turn
  trainer.optimStep(optim.adamW({ lr: 5e-4 }));
  console.log((await fb.result()).loss);

  const { results } = await trainer.sample([{ messages: [{ role: "user", content: "Hi" }] }], { maxTokens: 64 }).result();
  const sample = results[0]!.samples[0]!; // tokens: Int32Array, logprobs: Float32Array
  trainer.forwardBackward([Datum.fromSample(results[0]!, sample)]);

  const { checkpoint } = await trainer.saveState().result();
  const { artifact } = await trainer.export({ name: "my-lora" }).result();
  console.log(checkpoint.id, artifact.ref);
} finally {
  await trainer.close(); // drains pending ops, saves final state, releases the GPU
}
```

- **RL & snapshots:** `losses.ppo`, `losses.stableReinforce`, `losses.importanceSampling`, `losses.cispo`, `losses.dro`, `losses.linear`, and `trainer.snapshot()` for frozen concurrent sampling (see [docs/TRAINER_API.md](../../docs/TRAINER_API.md) for a multi-turn `continue` loop).
- **Decoupled sampling & streaming:** use `await grad.openSampler({ model: "qwen/qwen3-8b", maxCostUsd: 10 })` for sample-only sessions with adapter hot-swap, and `for await (const delta of trainer.sampleStream(...))` for live token streaming.
- **Custom gradients:** PyTorch `CustomLoss` is Python-only; in TypeScript, pass your per-token gradients as `coefficients` with `losses.linear()`.

## Configuration, retries, and errors

Configuration resolves in the standard order: constructor options (`new Grad({ baseURL, apiKey, profile, timeoutMs, maxRetries })`) → `GRADIATED_PROFILE` → `GRADIATED_API_KEY`/`GRADIATED_BASE_URL` → `default` profile from `grad login` → `https://api.gradiated.com`. Every method accepts `{ signal }` (`AbortSignal`).

Requests default to a 60 s per-attempt timeout (downloads and SSE streams use an idle timeout) and retry twice on `408`/`429`/`5xx` with jittered backoff honoring `Retry-After`. Every `POST` reuses one `Idempotency-Key` across retries (or `{ idempotencyKey }` on creates). Redirects leaving the API origin are refused.

Every error extends `GradError` (`status`, `code`, `requestId`):
`BadRequestError`, `AuthenticationError`, `PermissionDeniedError`, `NotFoundError`, `ConflictError`, `ValidationError` (`fieldErrors`), `RateLimitError`, `QueueLimitError` (429 `queue_limit`, never retried), `FeatureUnavailableError`, `InferenceUnavailableError`, `ServerError`, `RunFailedError`, `EvalFailedError`, `ImportFailedError`, `ArtifactImportFailedError`, `WaitTimeoutError`, `TrainerOpError`, and `PaginationLoopError`.
