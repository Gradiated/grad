# Use your model in production (Rust)

Train a decision model or a router with grad, deploy it on Gradiated Cloud, and call it from your service. The same typed handles exist in [Python](python.md), [TypeScript](typescript.md) and [Go](go.md); [MODEL_CONTRACTS.md](../MODEL_CONTRACTS.md) specifies what they share.

## Install

```toml
[dependencies]
grad = { package = "grad-sdk", version = "0.2" }
schemars = "1"                       # types your decision schemas (also re-exported as grad::schemars)
serde = { version = "1", features = ["derive"] }
```

## Deploy

```rust
let client = grad::Client::new();
let dep = client.deploy("support-triage@latest", grad::DeployOptions { model: Some("support-triage".into()), ..Default::default() }).await?;
// dep.model, dep.version, dep.status == "support-triage", "2026-12-03-1", "serving"
```

`deploy` publishes the artifact (`name@version`, a run, or an artifact name) as a version of the model (idempotent), waits until serving has tested it (`wait`), and promotes it (`promote`; otherwise call it as `dep.reference`), like `grad deploy`. Failures are `Error::Model` with `code()` `deploy_rejected`, `deploy_unavailable`, `deploy_timeout` or `run_has_no_artifact`.

## Train with the same schema

```rust
let recipe = grad::RecipeSpec::new(grad::RecipeKind::Decision).schema::<Triage>()?;
```

The type's questions are sent as `recipe.questions`; records need only a state and answers keyed by field name, checked at plan time. Routers: `RecipeSpec::new(RecipeKind::Router).candidates::<Model>()?`.

## Call a decision model

Define the questions once, as a serde + schemars type. Each field is a question and its doc comment is the question text: `bool` is yes/no, an enum a choice, a bounded integer a score.

```rust
#[derive(Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Team { Billing, Technical, Account }

#[derive(Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
struct Triage {
    /// Does this ticket need a human right now?
    escalate: bool,
    /// Which team should handle it?
    #[schemars(extend("x-grad-options" = {"billing": "Charges, refunds, invoices"}))]
    category: Team,
    /// How urgent is it?
    #[schemars(range(min = 1, max = 5))]
    urgency: u8,
}

let triage = client.decision::<Triage>("support-triage")?;   // "support-triage@v3" pins a version
let r = triage.decide(&serde_json::json!(ticket), grad::DecideOptions::default()).await?;
if let Some(t) = &r.data { if t.escalate { /* page a human */ } }
r.answers["category"]; r.id; r.version;
```

- `DecideOptions { only: Some(vec!["escalate".into()]), .. }` asks a subset (`r.values` holds the answers; `r.data` is `None` when a required field wasn't asked); `default: Some(fallback)` returns that answer (with `r.fallback`) when the deployed model can't answer (never on `ContractMismatch`); `decide_many(&states, options, Some(8))` keeps input order.
- It always sends the **trained** question wording from the deployed version.
- On first use it checks `Triage` against the deployed version's contract: a structural difference is `Error::Model` with kind `ContractMismatch` (its `check` lists each difference); different wording only logs a warning.
- Failures are `Error::Model(m)` after retrying 408/429/5xx and connection failures within the timeout (default 30 s): match `m.kind` (`NotFound`, `RateLimited`, `Unavailable`, `DeadlineExceeded`, `InvalidInput`).

## Route with a router

```rust
#[derive(Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
enum Model {
    #[serde(rename = "openai/gpt-5-mini")] Mini,
    #[serde(rename = "openai/gpt-5.5")] Full,
}

let router = client.router::<Model>("support-router", grad::RouterOptions::new("openai/gpt-5.5"))?;
let pick = router.select(&messages, grad::SelectOptions::default()).await?; // pick.model: Model
```

`client.router::<String>(...)` is the untyped form. An enum's variants are the candidates, checked against the deployed router's; `router.select_among(&messages, &[Model::Full], ...)` restricts one call, and `SelectOptions<Model>` types its `candidates` and `fallback`. `select` returns the fallback (yours, else the trained one) with `fallback: true` on a timeout, an error or a candidate mismatch, unless `strict`. Its timeout defaults to 3 s (`RouterOptions::timeout` or `SelectOptions::timeout` to change it).

## Check in CI

```rust
let check = client.check_decision::<Triage>("support-triage@v3").await?;   // or router.check()
assert!(check.ok(), "{}", check.report());
```

Or `grad check support-triage --schema triage.json` with `schemars::schema_for!(Triage)` written to a file (exit code 5 on a mismatch).

## Discover

`client.model("support-triage")?`: `.kind()`, `.contract(false)`, `.versions()`. Deployed models are served on Gradiated Cloud only.
