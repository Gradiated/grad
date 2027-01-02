# `@gradiated/grad` (TypeScript)

TypeScript SDK for `grad`: push datasets, preview and launch fine-tuning runs, stream lifecycle events, evaluate models, download or upload verified artifacts, and drive interactive GPU trainers.

- **ESM with full TypeScript types**, Node 20+ (and erasable-syntax-only for Node 22+/24+ native type stripping).
- **Browser-safe** except file helpers (`importFile`, `download`, `Context.fromFile`) and reading the config file, which load `node:fs` lazily.

```bash
npm install @gradiated/grad
grad login                       # Node.js on Grad Cloud
```

For a local workspace, skip `grad login` and run the following commands.

```bash
grad --profile local ui --no-open                  # workspace with tiny CPU test models (brew install gradiated/tap/grad)
export GRADIATED_PROFILE=local    # or set GRADIATED_BASE_URL + GRADIATED_API_KEY (or GRAD_API_KEY)
```

## Quickstart

```ts
import { Grad, recipes } from "@gradiated/grad";

const grad = new Grad(); // `apiKey`, GRADIATED_API_KEY, or a profile's `api_key`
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

## Posting agent evaluation outputs

Grad 0.8 checks the thinking settings used for each rollout. When calling
`postOutputs`, set `thinking` and `preserve_thinking` on each output to the values
actually used. Setting either field at creation pins both. Every output must
then include both, even for `auto` and `false`. Missing or conflicting settings
return `eval_settings_mismatch` (HTTP 422). Leave both unset at creation only
for legacy workflows. Such evaluations cannot be paired with a pinned baseline.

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

## Use your model in production

Deploy a trained decision model or router on Gradiated Cloud, then call it with a handle typed by your own schema ([docs/production/typescript.md](https://github.com/Gradiated/grad/blob/main/docs/production/typescript.md)):

```ts
const dep = await grad.deploy(run, { model: "support-triage" }); // waits for serving, promotes; dep.status === "serving"

const Triage = z.object({
  escalate: z.boolean().describe("Does this ticket need a human right now?"),
  category: z.enum(["billing", "technical", "account"]).describe("Which team should handle it?"),
});
const r = await grad.decision("support-triage", { schema: Triage }).decide(ticket);
r.escalate, r.category, r.answers.category?.confidence, r.id; // throws typed errors; { default } opts into a fallback

const router = grad.router("support-router", { candidates: ["openai/gpt-5-mini", "openai/gpt-5.5"] as const });
const pick = await router.select(messages); // pick.model is typed; fails open; 3 s default timeout
```

`decide` sends the deployed version's trained wording and checks your schema against its contract first (`ContractMismatch`); `grad.check(Triage, "support-triage")` and `grad check` do the same in CI. Deployed models are served on Gradiated Cloud only.

### Route native provider requests

`select` accepts your existing request object. Gradiated has no dependency on the provider SDKs. Set up a router for your deployed model, then use any of the request shapes below.

```ts
import { Grad } from "@gradiated/grad";

const router = new Grad().router("support-router");
```

**OpenAI Chat Completions**

```ts
import type { ChatCompletionCreateParams } from "openai/resources/chat/completions";

const chat: ChatCompletionCreateParams = {
  model: "gpt-5.5",
  messages: [
    { role: "system", content: "Keep answers brief." },
    { role: "user", content: "Where is my order?" },
  ],
};
const chatDecision = await router.select(chat);
// Existing calls can still pass chat.messages directly.
```

**OpenAI Responses**

```ts
import type { ResponseCreateParams } from "openai/resources/responses/responses";

const responses: ResponseCreateParams = {
  model: "gpt-5.5",
  instructions: "Keep answers brief.",
  input: [{ role: "user", content: [{ type: "input_text", text: "Where is my order?" }] }],
};
const responsesDecision = await router.select(responses);
// input also accepts the string "Where is my order?".
```

**Anthropic Messages**

```ts
import type { MessageCreateParams } from "@anthropic-ai/sdk/resources/messages";

const anthropic: MessageCreateParams = {
  model: "claude-sonnet-5-5",
  max_tokens: 300,
  system: "Keep answers brief.",
  messages: [{ role: "user", content: "Where is my order?" }],
};
const anthropicDecision = await router.select(anthropic);
```

**Gemini GenerateContent**

```ts
import type { GenerateContentParameters } from "@google/genai";

const gemini: GenerateContentParameters = {
  model: "gemini-3.1-pro-preview",
  config: { systemInstruction: "Keep answers brief." },
  contents: [{ role: "user", parts: [{ text: "Where is my order?" }] }],
};
const geminiDecision = await router.select(gemini);
```

The result contains the chosen model, candidate probabilities, decision ID, router version, and fallback flag. Use the result to choose the provider model and send your original request to that provider. `select` reads the request without changing it or generating a reply.

You can pass `anthropic.messages` directly when you have no separate `system` instruction. Grad detects Anthropic tool blocks in message lists. Bare Chat Completions arrays keep their existing behavior. For an ambiguous input, `format` can select `openai_chat`, `openai_responses`, `anthropic`, or `gemini` explicitly. Request objects, detected tool histories, and explicitly formatted inputs normalize and validate the content before sending it.

The router uses inline text, instructions and function call history. It preserves structured text order, call IDs and results. Gemini results with no call ID match the unique pending call with the same name. Generation settings and ancillary metadata such as cache hints and annotations are ignored. Unsupported media, opaque history references, and unrepresentable tool blocks throw `RouterInputError` before any request or fallback. `candidates`, `timeoutMs`, `strict`, and `fallback` still apply to the model decision.

## Configuration, retries, and errors

Configuration resolves in the standard order: constructor options (`new Grad({ baseURL, apiKey, profile, timeoutMs, maxRetries })`) → selected profile `api_key` (`profile` / `GRADIATED_PROFILE`) → `GRADIATED_API_KEY` / `GRAD_API_KEY` and `GRADIATED_BASE_URL` → profile `api_key` (`~/.config/gradiated/config.json`, bound to the profile's `base_url`) → `https://api.gradiated.com`. Every method accepts `{ signal }` (`AbortSignal`).

The SDK follows the CLI and ignores relative `XDG_CONFIG_HOME` values. Set an absolute path or pass `configPath` to read API keys from a specific file.

Run `grad login` once and keep `grad` on your PATH. `new Grad()` uses your selected CLI profile for training and evaluation. The SDK caches short-lived grants in memory. The CLI renews the login automatically. Set `GRADIATED_PROFILE` to choose another profile before starting the script. CLI login requires standalone Node.js with a standard executable name (`node`, `nodejs`, or a versioned or debug build such as `node-22.1` or `node_g`). The SDK runs a small lookup script with the current Node executable. It skips unrecognized executable names because starting an embedded runtime can relaunch the entire application. Use an API key with custom names such as `custom-node-debug`, Electron, Bun, Deno or packaged applications.

The Grad CLI shipped in v0.14.0 and earlier cannot provide SDK login credentials. Check `grad --version` and upgrade the CLI on your PATH alongside the SDK. For development builds, use the same revision for both.

Install `grad` in a trusted directory listed on PATH by absolute path. The SDK skips the working directory, its subdirectories and links into that tree. When you run from your home directory or a local filesystem root, subdirectories are allowed unless that directory contains `.git` or `grad.toml`. On Windows the target must be an `.exe` file. The SDK runs PATH lookup in a separate Node process so it can stop a stalled network lookup. If Node requires a custom library search path on Unix, use absolute directories outside the working tree. The SDK filters library paths before starting either process.

When a grant has 30 seconds or less left, the next request starts a shared background renewal. Requests can keep using that grant until five seconds before expiry, including during a temporary outage. After a temporary failure, the SDK waits five seconds before trying another background renewal. A 401 or an explicit CLI refusal stops reuse immediately. Requests without a usable grant bypass the cooldown and wait for renewal.

A CLI login gives the SDK read and write access to datasets, runs and artifacts. To list data sources, use an API key with `sources:read`. For router selections and model decisions, set a workspace API key. Both check credentials before starting the inference timeout. If loading credentials takes more than ten seconds, a decision can use its supplied default. When the check confirms a CLI-only login, both raise `api_key_required` even if you supply a fallback or default.

Explicit API keys, environment keys and saved profile keys take precedence over login. Use `GRADIATED_API_KEY` for CI. A saved credential stays bound to its server. Local stacks still work without a Cloud login. If a local profile selects a CLI login, keep `grad` on PATH or choose a profile without a saved login.

A zero or negative `timeoutMs` fails immediately without starting login or sending a request. Each attempt has one timeout budget across all redirect hops, including requests using API keys. For CLI login, that budget also covers waiting for the CLI and replaying once after a rejected grant. If login times out before the request is sent, the SDK can retry within `maxRetries` and reuse the pending renewal. Once transmission starts, a timeout on a POST without an idempotency key ends the request.

Requests default to a 60 s per-attempt timeout (downloads and SSE streams use an idle timeout) and retry twice on `408`/`429`/`5xx` with jittered backoff honoring `Retry-After`. A keyed `POST` reuses one `Idempotency-Key` across retries (or `{ idempotencyKey }` on creates). Redirects leaving the API origin are refused.

Every error extends `GradError` (`status`, `code`, `requestId`):
`BadRequestError`, `AuthenticationError`, `PermissionDeniedError`, `NotFoundError`, `ConflictError`, `ValidationError` (`fieldErrors`), `RateLimitError`, `QueueLimitError` (429 `queue_limit`, never retried), `FeatureUnavailableError`, `InferenceUnavailableError`, `ServerError`, `RunFailedError`, `EvalFailedError`, `ImportFailedError`, `ArtifactImportFailedError`, `WaitTimeoutError`, `TrainerOpError`, and `PaginationLoopError`.
