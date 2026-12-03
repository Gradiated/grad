# `grad-sdk` (Rust)

Rust SDK for `grad`: push datasets, preview and launch fine-tuning runs, stream lifecycle events, evaluate models, manage verified artifacts, and drive interactive GPU trainers.

- **Async on Tokio** (`reqwest` with `rustls`).
- Crate name: `grad-sdk`, imported as `grad`. Powers the `grad` CLI.

```bash
cargo add grad-sdk serde_json
cargo add tokio --features macros,rt-multi-thread
grad local up --dev-models        # local stack with tiny CPU test models (brew install gradiated/tap/grad)
export GRADIATED_PROFILE=local    # or run `grad login` / set GRADIATED_BASE_URL + GRADIATED_API_KEY
```

## Quickstart

```rust,no_run
use grad::{Client, CreateOptions, DownloadOptions, PlanRunRequest, RecipeKind, RecipeSpec, WaitOptions};
use serde_json::json;

#[tokio::main]
async fn main() -> grad::Result<()> {
    let client = Client::new(); // resolves GRADIATED_PROFILE, env vars, or `grad login`
    client.datasets().push("sql-quickstart", &[
        json!({"messages": [{"role": "user", "content": "Count active users."}, {"role": "assistant", "content": "SELECT count(*) FROM users WHERE active;"}]}),
        json!({"messages": [{"role": "user", "content": "Revenue by plan."}, {"role": "assistant", "content": "SELECT plan, sum(amount_usd) FROM invoices GROUP BY plan;"}]}),
    ]).await?;
    let recipe = RecipeSpec::new(RecipeKind::Sft).model("test/tiny-qwen3"); // CPU dev model; on GPUs use e.g. "qwen/qwen3-8b"
    let req = PlanRunRequest::new("sql-quickstart", "sql-helper", recipe).max_cost_usd(5.0);
    let plan = client.runs().plan(&req).await?; // $0 preview: defaults, warnings, cost
    println!("~${:.4} for {} steps, {} warnings", plan.estimated_cost_usd, plan.estimated_steps, plan.warnings.len());
    let run = client.runs().create(&req, &CreateOptions::default()).await?;
    let run = client.runs().wait(&run.id, &WaitOptions::default()).await?;
    println!("{} {}", run.status, run.artifact_id.clone().unwrap_or_default()); // completed sql-helper@2026-11-28-1
    let dir = DownloadOptions::extract("./sql-helper"); // SHA-256-verified PEFT directory
    client.artifacts().download("sql-helper@latest", &dir).await?;
    Ok(())
}
```

## Following a run

`client.runs().events(id, true)` returns a `RunEventStream` of typed `RunEvent` variants (`Phase`, `Metric`, `Checkpoint`, `Attempt`, `Warning`, `Log`, `Completed`) with transparent `Last-Event-ID` reconnects. Use `wait_with_events` to wait with a callback, or pass `follow = false` to read stored events.

```rust,no_run
# async fn f(client: &grad::Client) -> grad::Result<()> {
let mut events = client.runs().events("run_123", true);
while let Some(ev) = events.next().await {
    match ev? {
        grad::RunEvent::Metric(m) => println!("step {} loss {}", m.step, m.metric.loss),
        grad::RunEvent::Attempt(a) => println!("{}", a.message),
        _ => {}
    }
}
# Ok(()) }
```

## Integrations and sources

Connect a provider once as an integration; sources, HF imports and loggers then name it (or use the workspace's only one of that provider). Credentials are write-only, and `Debug` never prints them.

```rust,no_run
use grad::{CreateIntegration, Credentials, IntegrationUpdate, SourceOptions, SourceProvider};
# async fn f(client: &grad::Client) -> grad::Result<()> {
let lf = client
    .integrations()
    .create(&CreateIntegration::new("langfuse").credentials(Credentials::langfuse("pk-lf-...", "sk-lf-...")))
    .await?;
let lf = client.integrations().test(&lf).await?; // status "active" or "failing" (last_error)

let provider = SourceProvider::from_integration(&lf).filter("has_feedback", true);
let opts = SourceOptions { schedule: Some("*/15 * * * *".into()), ..Default::default() };
client.sources().create_with("support-prod", &provider, &opts).await?;

// Rotate one key; paused sources using the integration resume.
let rotate = IntegrationUpdate::credentials(Credentials { secret_key: Some("sk-lf-new".into()), ..Default::default() });
client.integrations().update("langfuse", &rotate).await?;
# Ok(()) }
```

Deleting an integration in use is `Error::Conflict` with `err.used_by()`; leaving out the integration where several of the provider exist is `Error::Validation` (`integration_ambiguous`) with `err.integration_choices()`.

## Interactive trainers

Drive a LoRA on a GPU op by op ([docs/TRAINER_API.md](../../docs/TRAINER_API.md)). `client.trainers().create`, `resume`, and `session` return a `TrainerSession`. Each async op method submits the op in strict `seq` order and returns an `OpFuture` once queued — pipeline the next op before awaiting `.result().await`:

```rust,no_run
use grad::{AdamW, ChatMessage, Datum, Loss, Prompt, SampleOptions, TrainerOptions};
# async fn f(client: &grad::Client) -> grad::Result<()> {
let mut s = client.trainers().create("qwen/qwen3-8b", &TrainerOptions::new(20.0)).await?;
let chat = Datum::chat(vec![ChatMessage::user("Hi"), ChatMessage::assistant("Hello!")]);
let fb = s.forward_backward(&[chat], Loss::default()).await?; // cross-entropy, queued
s.optim_step(AdamW::new(5e-4)).await?;                        // queued behind it
println!("loss {}", fb.result().await?.loss);

let groups = s.sample(&[Prompt::chat(vec![ChatMessage::user("Hi")])], &SampleOptions::new(64)).await?;
let g = groups.result().await?.remove(0); // prompt_tokens: Vec<i32>; samples[i].tokens, .logprobs
s.forward_backward(&[Datum::from_sample(&g.prompt_tokens, &g.samples[0])], Loss::default()).await?;

let saved = s.save_state(None).await?.result().await?;
let exported = s.export(Some("my-lora")).await?.result().await?;
s.close(false).await?; // drains pending ops, saves final state, releases the GPU
# let _ = (saved, exported); Ok(()) }
```

- **Token datums & RL losses:** construct token datums with `Datum::tokens(vec).weights(w)` or `.coefficients(c)` and train with `Loss::CrossEntropy`, `Loss::Linear`, `Loss::Ppo`, `Loss::StableReinforce`, `Loss::ImportanceSampling`, `Loss::Cispo`, or `Loss::Dro`.
- **Snapshots, streaming, & decoupled sampling:** use `s.snapshot().await?` for frozen concurrent rollouts, `s.sample_stream(...)` for SSE token deltas, and `client.open_sampler(model, &opts).await?` (`SamplingClient`) for sample-only sessions with adapter hot-swap.
- **Error split:** a request rejected at submit time (`budget_exceeded`, `datum_too_long`) returns `Err` from the op method without advancing `seq`; a worker-side op failure returns `Error::TrainerOp` from `.result().await`.
- **Custom gradients:** PyTorch `CustomLoss` is Python-only; in Rust, compute gradients locally and send them via `Loss::Linear`.

## Routing with a published router

A router trained with the router recipe and published on Gradiated Cloud tells you which model to call; you call it with your own client, keys and billing:

```rust,no_run
# async fn run(messages: Vec<serde_json::Value>) -> grad::Result<()> {
let client = grad::Client::new();
let router = client.router("acme/support-router", grad::RouterOptions::new("openai/gpt-5.5")); // no network call
let pick = router.select(&messages, grad::SelectOptions::default()).await?; // 300 ms default timeout
// call pick.model with your own LLM client
# Ok(()) }
```

`select` returns a `RouterSelection` (`model`, `confidence`, `probabilities`, `decision_id`, `router_version`, `fallback`) and errors only on invalid arguments unless `SelectOptions { strict: true, .. }`. `candidates` restricts one call to some of the trained candidates (for example while a provider is down). Without `candidates`, the trained candidates come from the router's metadata, which loads in the background under its own 5-second budget, never inside `select`'s timeout. It is refreshed every 5 minutes while the cached copy keeps serving, and re-read after the router rejects a request. Until the first load finishes, `select` falls back. Requests then name the exact version whose candidates are offered (`org/name/<version>`). **Pass `candidates` to the handle for a single round trip per call and no metadata reads.** Warnings go through the `log` crate. It never raises on a router failure (timeout, busy, unknown candidate, a server that isn't Cloud): it returns the fallback with `fallback` set and logs a warning, unless you ask for strict mode. Probabilities are each candidate's calibrated success probability, independent of each other (not a distribution). To join decisions to the traces your observability tool records, put the decision ID and router version in your LLM call's metadata; it's optional. Routers are served on Gradiated Cloud only; self-hosted, load the bundle with `RouterPolicy` and the reference loader in [docs/ARTIFACT_FORMATS.md](https://github.com/Gradiated/grad/blob/main/docs/ARTIFACT_FORMATS.md#router_bundle).

## Configuration, retries, and errors

Configuration resolves in standard order: `Client::builder()` options → selected profile (`GRADIATED_PROFILE`) → `GRADIATED_API_KEY`/`GRADIATED_BASE_URL` → `default` profile from `grad login` → `https://api.gradiated.com`. Saved profile credentials are only sent to their profile's base URL.

Requests default to a 60 s per-attempt timeout (downloads, uploads, and SSE streams use connect/idle timeouts) and retry twice with jittered backoff on `408`, `429`, and `5xx`, reusing one `Idempotency-Key` per `POST`. A `Retry-After` over 60 s or `429 queue_limit` returns immediately.

Every call returns `grad::Result<T>`. `grad::Error` maps each problem to a typed variant (`Authentication`, `PermissionDenied`, `NotFound`, `Conflict`, `Validation`, `RateLimit`, `QueueLimit`, `FeatureUnavailable`, `InferenceUnavailable`, `Server`, `TrainerOp`, `Connection`, `Timeout`, `ChecksumMismatch`, ...) carrying `code`, `detail`, and `request_id`.
