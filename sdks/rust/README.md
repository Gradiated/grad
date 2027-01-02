# `grad-sdk` (Rust)

Rust SDK for `grad`: push datasets, preview and launch fine-tuning runs, stream lifecycle events, evaluate models, manage verified artifacts, and drive interactive GPU trainers.

- **Async on Tokio** (`reqwest` with `rustls`).
- Crate name: `grad-sdk`, imported as `grad`. Powers the `grad` CLI.

```bash
cargo add grad-sdk serde_json
cargo add tokio --features macros,rt-multi-thread
grad login                       # Grad Cloud
```

For a local workspace, skip `grad login` and run the following commands.

```bash
grad --profile local ui --no-open                  # workspace with tiny CPU test models (brew install gradiated/tap/grad)
export GRADIATED_PROFILE=local    # or set GRADIATED_BASE_URL + GRADIATED_API_KEY
```

## Quickstart

```rust,no_run
use grad::{Client, CreateOptions, DownloadOptions, PlanRunRequest, RecipeKind, RecipeSpec, WaitOptions};
use serde_json::json;

#[tokio::main]
async fn main() -> grad::Result<()> {
    let client = Client::new(); // resolves GRADIATED_PROFILE, GRADIATED_API_KEY, or a profile's api_key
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

## Posting agent evaluation outputs

Grad 0.8 checks the thinking settings used for each rollout. When calling
`post_outputs`, set `thinking` and `preserve_thinking` on each output to the values
actually used. Setting either field at creation pins both. Every output must
then include both, even for `auto` and `false`. Missing or conflicting settings
return `eval_settings_mismatch` (HTTP 422). Leave both unset at creation only
for legacy workflows. Such evaluations cannot be paired with a pinned baseline.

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

Drive a LoRA on a GPU op by op ([docs/TRAINER_API.md](../../docs/TRAINER_API.md)). `client.trainers().create`, `resume`, and `session` return a `TrainerSession`. Each async op method submits the op in strict `seq` order and returns an `OpFuture` once queued - pipeline the next op before awaiting `.result().await`:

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

## Use your model in production

Deploy a trained decision model or router on Gradiated Cloud, then call it with a handle typed by your own serde + schemars type ([docs/production/rust.md](https://github.com/Gradiated/grad/blob/main/docs/production/rust.md)):

```rust,ignore
let dep = client.deploy("support-triage@latest", grad::DeployOptions::default()).await?; // dep.status == "serving"

let triage = client.decision::<Triage>("support-triage")?; // Triage: Deserialize + JsonSchema, doc comments are the questions
let r = triage.decide(&serde_json::json!(ticket), grad::DecideOptions::default()).await?; // r.data, r.answers, r.id

let router = client.router::<Model>("support-router", grad::RouterOptions::default())?; // Model: an enum of model IDs
let pick = router.select(&messages, grad::SelectOptions::default()).await?;              // fails open; 3 s default timeout
```

`decide` sends the deployed version's trained wording and checks your type against its contract first (`Error::Model` with kind `ContractMismatch`); `client.check_decision::<Triage>(name)` and `grad check` do the same in CI. Deployed models are served on Gradiated Cloud only.

## Configuration, retries, and errors

Run `grad login` once and keep `grad` on your PATH. `Client::new()` uses your selected CLI profile for training and evaluation. The SDK caches short-lived grants in memory. The CLI renews the login automatically. Set `GRADIATED_PROFILE` to choose another profile before starting the script.

The Grad CLI shipped in v0.14.0 and earlier cannot provide SDK login credentials. Check `grad --version` and upgrade the CLI on your PATH alongside the SDK. For development builds, use the same revision for both.

Install `grad` (`grad.exe` on Windows) in a trusted directory listed on PATH by absolute path. The SDK skips the working directory, its subdirectories and links into that tree. When you run from your home directory or a local filesystem root, subdirectories are allowed unless that directory contains `.git` or `grad.toml`.

When a grant has 30 seconds or less left, the next request starts a shared background renewal. After a temporary failure the SDK waits five seconds before trying another background renewal. Requests can keep using the grant until five seconds before expiry. A 401 or an explicit CLI refusal stops reuse immediately. Requests without a usable grant bypass the cooldown and wait for renewal.

A CLI login gives the SDK read and write access to datasets, runs and artifacts. To list data sources, use an API key with `sources:read`.

Explicit API keys, environment keys and saved profile keys take precedence over login. Use `GRADIATED_API_KEY` for CI. A saved credential stays bound to its server. Local stacks still work without a Cloud login. If a local profile selects a CLI login, keep `grad` on PATH or choose a profile without a saved login.

The HTTP timeout starts after CLI login renewal. To bound the entire call, including login and retries, wrap the SDK future in `tokio::time::timeout`. CLI discovery and startup share a 65-second limit. After a timeout, another request can retry while the operating system finishes a stalled lookup. Each process can have up to 16 login workers, including stalled lookups. At capacity, requests can still use a valid cached grant. Requests that need a new grant fail until a worker finishes. A confirmed helper has a separate 65 seconds to save the renewed login. A shared renewal can finish after the caller times out.

Polling waits use one deadline for login, status requests, backoff and any final artifact fetch. If a regular poll interval reaches the deadline, the SDK allows one last status check with up to one extra second, including login. The final check cannot retry. A transient failure, unreadable response or rejected renewable login on that check returns `Error::WaitTimeout` with the last known status, even with `max_transient_errors` set to zero. A rejected API key still returns `Error::Authentication`. A zero timeout returns `Error::WaitTimeout` before the first request. Use `get` for a single status check. If an import finishes at the deadline, you can fetch its artifact separately.

After scoring succeeds, `datasets().wait_scored()` fetches current dataset metadata with the normal request timeout, even when the last check reported completion. The server reports completion after score publication. Another write can advance the dataset head before the fetch. To read the scored records, pass the eval's `scored_dataset_version` as the version to `datasets().records()` after converting it to `u64`.

Requests default to a 60 s per-attempt timeout (downloads, uploads, and SSE streams use connect/idle timeouts) and retry twice with jittered backoff on `408`, `429`, and `5xx`, reusing one `Idempotency-Key` per `POST`. A `Retry-After` over 60 s or `429 queue_limit` returns immediately.

Every call returns `grad::Result<T>`. `grad::Error` maps each problem to a typed variant (`Authentication`, `PermissionDenied`, `NotFound`, `Conflict`, `Validation`, `RateLimit`, `QueueLimit`, `FeatureUnavailable`, `InferenceUnavailable`, `Server`, `TrainerOp`, `Connection`, `Timeout`, `ChecksumMismatch`, ...) carrying `code`, `detail`, and `request_id`.
