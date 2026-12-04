# Use your model in production (Go)

Train a decision model or a router with grad, deploy it on Gradiated Cloud, and call it from your service. The same typed handles exist in [Python](python.md), [TypeScript](typescript.md) and [Rust](rust.md); [MODEL_CONTRACTS.md](../MODEL_CONTRACTS.md) specifies what they share.

## Install

```bash
go get github.com/Gradiated/grad/sdks/go
export GRADIATED_API_KEY=grad_...
```

## Deploy

```go
client := grad.NewClient()
dep, err := client.Deploy(ctx, run.ID, &grad.DeployOptions{Model: "support-triage"})
// dep.Model, dep.Version, dep.Status == "support-triage", "2026-12-03-1", "serving"
```

`Deploy` publishes the artifact (`name@version`, a run, or an artifact name) as a version of the model (idempotent), waits until serving has tested it unless `NoWait`, and promotes it unless `NoPromote` (then call it as `dep.Ref`). It works for decision models, routers and LoRA chat models, like `grad deploy`. Failures are `*grad.DeployError` (`Code`: `grad.DeployRejected`, `DeployUnavailable`, `DeployTimeout`, `RunHasNoArtifact`).

## Train with the same schema

```go
run := client.Runs.Create(ctx, grad.RunParams{
	Dataset: grad.DatasetName("support-tickets"), Name: "support-triage",
	Recipe:  grad.DecisionModelRecipe{Schema: grad.Schema[Triage]()},
})
```

The struct's questions are sent as `recipe.questions`; records need only a state and answers keyed by json name, checked at plan time. Routers: `grad.RouterRecipe{Candidates: grad.CandidatesOf[Model]()}`.

## Call a decision model

Define the questions once, as a struct. Each field is a question (its json name) and its description is the question text: `bool` is yes/no, a string with enum values a choice, a bounded int a score.

```go
type Team string

func (Team) Values() []Team { return []Team{"billing", "technical", "account"} } // the choice options

type Triage struct {
	Escalate bool `json:"escalate" jsonschema_description:"Does this ticket need a human right now?"`
	Category Team `json:"category" grad_options:"billing=Charges, refunds, invoices" jsonschema_description:"Which team should handle it?"`
	Urgency  int  `json:"urgency" jsonschema:"minimum=1,maximum=5" jsonschema_description:"How urgent is it?"`
	Mood     string `json:"mood" jsonschema:"enum=calm,enum=annoyed,enum=furious" grad:"ordinal" jsonschema_description:"How upset is the customer?"`
}

triage, err := grad.Decision[Triage](client, "support-triage") // "support-triage@v3" pins a version
r, err := triage.Decide(ctx, ticket, nil)                     // text, a JSON-serializable value, or chat messages
if r.Data.Escalate {
	route(r.Data.Category)
}
r.Answers["category"].Choice.Confidence; r.Answers["urgency"].Score.Expected; r.ID; r.Version
```

- `&grad.DecideOptions[Triage]{Only: []string{"escalate"}}` asks a subset; `Default: &fallback` returns that answer (with `r.Fallback`) when the deployed model can't answer (never on `ErrContractMismatch`); `DecideMany(ctx, xs, opts, 8)` keeps input order.
- It always sends the **trained** question wording from the deployed version.
- On first use it checks `Triage` against the deployed version's contract: a structural difference is an error matching `grad.ErrContractMismatch` (its `*grad.DeployedModelError` carries the `Check`); different wording only logs a warning.
- Failures are `*grad.DeployedModelError` after retrying 408/429/5xx and connection failures within the timeout (default 30 s): match `grad.ErrModelNotFound`, `ErrRateLimited`, `ErrUnavailable` (`ErrDeadlineExceeded`), `ErrInvalidInput` with `errors.Is`.

## Route with a router

```go
type Model string

const (
	Mini Model = "openai/gpt-5-mini"
	Full Model = "openai/gpt-5.5"
)

func (Model) Values() []Model { return []Model{Mini, Full} } // the candidates

router := grad.Router[Model](client, "support-router", grad.RouterOptions{Fallback: string(Full)})
pick, _ := router.Select(ctx, messages, nil) // pick.Model is a Model; never fails unless Strict
```

`client.Router(name, opts)` is the untyped (`string`) form. Candidates come from `M`'s `Values()` method or `RouterOptions.Candidates`, and are checked against the deployed router's; `SelectAmong(ctx, messages, []Model{Full}, nil)` restricts one call. `Select` returns the fallback (yours, else the trained one) with `Fallback` set on a timeout, an error or a candidate mismatch, unless `Strict`. `Select`'s timeout defaults to 3 s (`RouterOptions.Timeout`).

## Check in CI

```go
check, err := triage.Check(ctx)            // or grad.CheckRouter(ctx, client, "support-router", candidates)
if !check.OK() { log.Fatal(check.Report()) }
```

Or `grad check support-triage --schema triage.json` (exit code 5 on a mismatch).

## Discover

`m, _ := client.Model("support-triage")`: `m.Kind(ctx)`, `m.Contract(ctx, false)`, `m.Versions(ctx)`. Deployed models are served on Gradiated Cloud only.
