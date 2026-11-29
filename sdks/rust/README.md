# grad-sdk (Rust)

Rust SDK for the Gradiated training platform: push datasets, preview and launch fine-tuning runs,
follow them as typed events, evaluate models, and download or upload artifacts. Async on tokio
(`reqwest` with rustls); the crate is `grad-sdk`, imported as `grad`. The `grad` CLI is built on it.

```sh
cargo add grad-sdk serde_json
cargo add tokio --features macros,rt-multi-thread
grad local up --dev-models        # a server on this machine with tiny CPU test models (brew install gradiated/tap/grad)
export GRADIATED_PROFILE=local    # or GRADIATED_BASE_URL + GRADIATED_API_KEY for your own server
```

## Quickstart

```rust,no_run
use grad::{Client, CreateOptions, DownloadOptions, PlanRunRequest, RecipeKind, RecipeSpec, WaitOptions};
use serde_json::json;

#[tokio::main]
async fn main() -> grad::Result<()> {
    let client = Client::new(); // GRADIATED_PROFILE, else GRADIATED_API_KEY and GRADIATED_BASE_URL, else `grad login`
    client.datasets().push("sql-quickstart", &[
        json!({"messages": [{"role": "user", "content": "Count active users."}, {"role": "assistant", "content": "SELECT count(*) FROM users WHERE active;"}]}),
        json!({"messages": [{"role": "user", "content": "Revenue by plan."}, {"role": "assistant", "content": "SELECT plan, sum(amount_usd) FROM invoices GROUP BY plan;"}]}),
    ]).await?;
    let recipe = RecipeSpec::new(RecipeKind::Sft).model("test/tiny-qwen3"); // a dev model; on a GPU server e.g. "qwen/qwen3-8b"
    let req = PlanRunRequest::new("sql-quickstart", "sql-helper", recipe).max_cost_usd(5.0);
    let plan = client.runs().plan(&req).await?; // $0 preview: defaults, warnings, cost
    println!("~${:.4} for {} steps, {} warnings", plan.estimated_cost_usd, plan.estimated_steps, plan.warnings.len());
    let run = client.runs().create(&req, &CreateOptions::default()).await?;
    let run = client.runs().wait(&run.id, &WaitOptions::default()).await?;
    println!("{} {}", run.status, run.artifact_id.clone().unwrap_or_default()); // completed sql-helper@2026-11-28-1
    let dir = DownloadOptions::extract("./sql-helper"); // the PEFT adapter, verified against its SHA-256
    client.artifacts().download("sql-helper@latest", &dir).await?;
    Ok(())
}
```

`cargo test` compiles this block (the README is the crate's documentation); the CLI's live suite
runs the same flow against a real server. `test/tiny-qwen3` has random weights, so its adapter is
for trying the workflow; the same code on a GPU server with a real base model trains a real one.

## Following a run

`client.runs().events(id, true)` is a `RunEventStream` of typed `RunEvent`s (phase, metric,
checkpoint, attempt, warning, log, completed). It reconnects with `Last-Event-ID` behind the
scenes, never repeats an event and ends after `completed`; `wait_with_events` waits with a
callback. Without `follow` it pages the events stored so far.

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

## Trainers (custom training loops)

A [trainer](../../docs/TRAINER_API.md) is a LoRA on one GPU worker that you drive op by op.
`client.trainers().create(model, &opts)` (a catalog id, or `name@version` of a `peft_lora`
artifact), `resume(checkpoint, &opts)` and `session(id)` return a `TrainerSession`; each op
method sends its POST (one at a time per session, in `seq` order; retries reuse the seq, so an
op never runs twice) and returns an `OpFuture` once the server queued it. Queue the next op
before awaiting a result: one long-poll brings every finished op of the session.

```rust,no_run
use grad::{AdamW, ChatMessage, Datum, Loss, Prompt, SampleOptions, TrainerOptions};
# async fn f(client: &grad::Client) -> grad::Result<()> {
let mut s = client.trainers().create("qwen/qwen3-8b", &TrainerOptions::new(20.0)).await?;
let chat = Datum::chat(vec![ChatMessage::user("Hi"), ChatMessage::assistant("Hello!")]);
let fb = s.forward_backward(&[chat], Loss::default()).await?; // cross-entropy, queued
s.optim_step(AdamW::new(5e-4)).await?;                        // queued right behind it
println!("loss {}", fb.result().await?.loss);

let groups = s.sample(&[Prompt::chat(vec![ChatMessage::user("Hi")])], &SampleOptions::new(64)).await?;
let g = groups.result().await?.remove(0); // prompt_tokens: Vec<i32>; samples[i].tokens, .logprobs
s.forward_backward(&[Datum::from_sample(&g.prompt_tokens, &g.samples[0])], Loss::default()).await?;

let saved = s.save_state(None).await?.result().await?; // resume(&saved.checkpoint.id, ...)
let exported = s.export(Some("my-lora")).await?.result().await?;
s.close(false).await?; // runs the ops already sent, saves the final state (last_checkpoint), frees the GPU; waits until closed
# let _ = (saved, exported); Ok(()) }
```

Token datums are `Datum::tokens(vec).weights(w)` for `Loss::CrossEntropy { scale }` or
`.coefficients(c)` for `Loss::Linear { scale }`. Unlike the Python, TypeScript and Go SDKs,
where every op method returns its future at once and a refused POST surfaces at `result()`,
the op methods here are `async`: a refused POST (`budget_exceeded`, `datum_too_long`) is the
method's own `Err`, without using up the seq, and a failed op is `Error::TrainerOp` from
`result()` (`code()`: `trainer_lost`, `invalid_datum`, ...). After a `seq_conflict`, a POST
with no answer, or an op future dropped mid-POST (a timeout, `select!`), the next op re-reads
the trainer's `next_seq`. `s.step()` follows each `optim_step` result read (`s.step` is the
trainer as last read). Start the next stage with `create(&exported.artifact.reference(), ...)`
(`name@version`). The session type is
`TrainerSession` because `Trainer` is the wire model (`get`, `list`, `list_all`, `ops` and
`close(id, abort)` return it; `grad trainers list|show|close` is built on them).
`CustomLoss` (a loss written in PyTorch) is Python only: it needs torch on the client.

## Configuration, retries and errors

The same precedence as every SDK and the CLI: builder arguments, the selected profile
(`GRADIATED_PROFILE`), `GRADIATED_API_KEY`/`GRADIATED_BASE_URL`, the `default` profile written by
`grad login`, then `https://api.gradiated.com`. A key saved in a profile is only sent to that
profile's server. Requests time out after 60 s per attempt (downloads, uploads and event streams
only have connect and read-idle timeouts) and retry twice with backoff and jitter: GET, PUT and
DELETE on 408, 429 and 5xx, and every public POST too, because it carries one `Idempotency-Key`
across its retries. A `Retry-After` above 60 s, and a `429 queue_limit`, return at once.

Every call returns `grad::Result<T>`; `grad::Error` has one variant per problem
(`Authentication`, `PermissionDenied`, `NotFound`, `Conflict`, `Validation`, `RateLimit`,
`QueueLimit`, `FeatureUnavailable`, `InferenceUnavailable`, `Server`, `Connection`, `Timeout`,
...), each carrying the server's `code`, `detail` and `request_id`.
