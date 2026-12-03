# `grad` (Go)

Go SDK for `grad`: push datasets, preview and launch fine-tuning runs, stream lifecycle events, evaluate models, download or upload verified artifacts, and drive interactive GPU trainers.

- **Standard library only** — zero external dependencies.
- **Go 1.24+** (`iter.Seq2` for paginated lists and event streams).

```bash
go get github.com/Gradiated/grad/sdks/go@latest
grad local up --dev-models        # local stack with tiny CPU test models (brew install gradiated/tap/grad)
export GRADIATED_PROFILE=local    # or run `grad login` / set GRADIATED_BASE_URL + GRADIATED_API_KEY
```

## Quickstart

```go
package main

import (
	"context"
	"fmt"
	"log"

	grad "github.com/Gradiated/grad/sdks/go"
)

func main() {
	ctx := context.Background()
	client := grad.NewClient() // resolves GRADIATED_PROFILE, env vars, or `grad login`
	dataset, err := client.Datasets.Push(ctx, "sql-quickstart", []grad.Trajectory{
		{Messages: []grad.Message{{Role: "user", Content: "Count active users."}, {Role: "assistant", Content: "SELECT count(*) FROM users WHERE active;"}}},
		{Messages: []grad.Message{{Role: "user", Content: "Revenue by plan."}, {Role: "assistant", Content: "SELECT plan, sum(amount_usd) FROM invoices GROUP BY plan;"}}},
	})
	if err != nil {
		log.Fatal(err)
	}
	params := grad.RunParams{Dataset: dataset, Name: "sql-helper", MaxCostUSD: 5,
		Recipe: grad.SFTRecipe{Common: grad.Common{Model: "test/tiny-qwen3"}}} // CPU dev model; on GPUs use e.g. "qwen/qwen3-8b"
	plan, err := client.Runs.Plan(ctx, params) // $0 preview: defaults, warnings, cost
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(plan)
	run, err := client.Runs.Create(ctx, params).Wait(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(run.Status, *run.ArtifactID) // completed sql-helper@2026-11-28-1
	if _, err := run.Download(ctx, "./sql-helper.grad.tar.gz"); err != nil { // SHA-256-verified bundle
		log.Fatal(err)
	}
}
```

Pass `grad.Extract()` to extract a verified PEFT directory (`adapter_config.json`, `adapter_model.safetensors`) ready for `vllm serve --enable-lora`:

```go
_, err := run.Download(ctx, "./sql-helper", grad.Extract())
```

## API overview

| Service | Key methods |
| --- | --- |
| `client.Datasets` | `Create`, `Get`, `List`, `Count`, `Push`, `PushFile`, `ImportFile`, `FromHF`, `FromBenchmark`, `Records`, `Render`, `Score`, `Filter` |
| `client.Integrations` | `Create`, `Get`, `List`, `Update`, `Delete`, `Test` |
| `client.Sources` | `Create`, `Get`, `List`, `Update`, `Sync`, `Delete` |
| `client.Imports` | `Get`, `List`, `Wait` |
| `client.Runs` | `Plan`, `Create`, `Get`, `List`, `Counts`, `Cancel`, `Resume`, `Events`, `Metrics`, `Checkpoints`, `Wait` |
| `client.Checkpoints` | `Get`, `Update`, `Promote` |
| `client.Artifacts` | `Get`, `List`, `Download`, `DownloadURL`, `Upload`, `FromHF`, `GetImport`, `ListImports`, `WaitImport` |
| `client.Evals` | `Plan`, `Create`, `Get`, `List`, `Cancel`, `Results`, `Failures`, `Wait` |
| `client.Trainers` | `Create`, `Resume`, `OpenSampler`, `Get`, `List`, `Close` |
| `client.Usage` | `Summary`, `List` |
| `client.Keys` / `Models` | `Create`, `Get`, `List`, `Revoke` / `List`, `Get` |
| `client.API` | Low-level generated client (one method per OpenAPI operation) |

- **Integrations:** connect a provider once, then use it from sources, HF imports and loggers. Credentials are write-only.

  ```go
  lf, err := client.Integrations.Create(ctx, grad.IntegrationParams{
  	Provider:    "langfuse",
  	Credentials: grad.Credentials{PublicKey: os.Getenv("LANGFUSE_PUBLIC_KEY"), SecretKey: os.Getenv("LANGFUSE_SECRET_KEY")},
  })
  err = lf.Test(ctx) // lf.Status: "active" or "failing" (lf.LastError)
  src, err := dataset.AddSource(ctx, grad.SourceParams{
  	Integration: lf, // optional when it's the workspace's only Langfuse integration
  	Filters:     map[string]any{"tags": []string{"prod"}, "has_feedback": true},
  	Schedule:    "*/15 * * * *",
  })
  // HF imports and loggers take an integration too:
  // grad.HFOptions{Integration: grad.IntegrationName("hf")}, grad.WandB("rl", "wandb", "").
  _, err = client.Integrations.Update(ctx, "langfuse", grad.IntegrationUpdate{Credentials: &grad.Credentials{SecretKey: newKey}})
  ```

  Deleting an integration in use is a `*grad.ConflictError`; `grad.IntegrationUsageOf(err)` lists what uses it. Leaving out the integration where several of the provider exist is a `*grad.ValidationError` `integration_ambiguous`; `grad.IntegrationChoicesOf(err)` lists them.
- **Recipes:** `SFTRecipe`, `DPORecipe`, `RouterRecipe`, `DecisionModelRecipe`, `CartridgeRecipe`, `EmbeddingRecipe`, `DistillRecipe`, `RewardModelRecipe`, and `RawRecipe`. Shared options live on embedded `grad.Common` (e.g. `grad.DPORecipe{Common: grad.Common{Model: sft.Artifact.Ref()}, Beta: 0.3}`).
- **Streaming & pagination:** list endpoints return `iter.Seq2[T, error]` (drain with `grad.Collect`). `run.Events(ctx, grad.EventsOptions{Follow: true})` yields typed `grad.RunEvent` values (`EventPhase`, `EventMetric`, `EventCheckpoint`, `EventAttempt`, `EventWarning`, `EventLog`, `EventCompleted`) with automatic `Last-Event-ID` reconnects.
- **Waits:** `Wait(ctx, opts...)` supports `WithWaitTimeout`, `WithOnStatus`, `WithOnMetric`, `WithOnEvent`, and `WithRubric`.
- **Idempotency:** set `IdempotencyKey` on `RunParams`, `EvalParams`, `UploadParams`, or `FromHFParams` to safely deduplicate creates across retries.

## Interactive trainers

Drive a LoRA on a GPU op by op ([docs/TRAINER_API.md](../../docs/TRAINER_API.md)). Each op returns an `*OpFuture[T]` immediately (`Result(ctx)`, `Done()`) and executes in strict `seq` order:

```go
tr, err := client.Trainers.Create(ctx, grad.TrainerParams{Model: "qwen/qwen3-8b", MaxCostUSD: 20})
if err != nil {
	return err
}
defer tr.Close(context.Background(), false) // drains pending ops, saves final state, releases GPU

chat := grad.Datum{Messages: []grad.Message{{Role: "user", Content: "Hi"}, {Role: "assistant", Content: "Hello!"}}}
fb := tr.ForwardBackward(ctx, []grad.Datum{chat}, nil) // nil defaults to grad.CrossEntropy{}
tr.OptimStep(ctx, grad.AdamW{LR: 5e-4})
loss, err := fb.Result(ctx)

out, err := tr.Sample(ctx, []grad.Prompt{{Messages: chat.Messages[:1]}}, grad.SampleOptions{MaxTokens: 64}).Result(ctx)
g := out.Results[0] // PromptTokens []int32; Samples[i].Tokens []int32, .Logprobs []float32
tr.ForwardBackward(ctx, []grad.Datum{grad.DatumFromSample(g.PromptTokens, g.Samples[0])}, nil)

saved, err := tr.SaveState(ctx, "").Result(ctx)
exported, err := tr.Export(ctx, "my-lora").Result(ctx)
```

- **RL & snapshots:** built-in losses (`CrossEntropy`, `Linear`, `PPO`, `StableReinforce`, `ImportanceSampling`, `CISPO`, `DRO`) and `tr.Snapshot(ctx)` for frozen concurrent sampling.
- **Decoupled sampling & streaming:** use `client.Trainers.OpenSampler(ctx, grad.SamplerParams{...})` for sample-only sessions with adapter hot-swap, and `tr.SampleStream(ctx, ...).Deltas(ctx)` for live SSE token streaming.
- **Custom gradients:** PyTorch `CustomLoss` is Python-only; in Go, compute gradients locally and pass them as `Coefficients` with `grad.Linear{}`.

## Routing with a published router

A router trained with `RouterRecipe` and published on Gradiated Cloud tells you which model to call; you call it with your own client, keys and billing:

```go
router := client.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5"}) // no network call
pick, _ := router.Select(ctx, messages, nil) // 300 ms default timeout; errors only on invalid arguments
// call pick.Model with your own LLM client
```

`Select(ctx, messages, &grad.SelectOptions{Candidates, Timeout, Strict})` returns a `*RouterSelection` (`Model`, `Confidence`, `Probabilities`, `DecisionID`, `RouterVersion`, `Fallback`). `Candidates` restricts one call to some of the trained candidates (for example while a provider is down). Without `candidates`, the trained candidates come from the router's metadata, which loads in the background under its own 5-second budget, never inside `select`'s timeout. It is refreshed every 5 minutes while the cached copy keeps serving, and re-read after the router rejects a request. Until the first load finishes, `select` falls back. Requests then name the exact version whose candidates are offered (`org/name/<version>`). **Pass `candidates` to the handle for a single round trip per call and no metadata reads.** Warnings go to `RouterOptions.Logger` (default `slog.Default()`). It never raises on a router failure (timeout, busy, unknown candidate, a server that isn't Cloud): it returns the fallback with `fallback` set and logs a warning, unless you ask for strict mode. Probabilities are each candidate's calibrated success probability, independent of each other (not a distribution). To join decisions to the traces your observability tool records, put the decision ID and router version in your LLM call's metadata; it's optional. Routers are served on Gradiated Cloud only; self-hosted, load the bundle with `RouterPolicy` and the reference loader in [docs/ARTIFACT_FORMATS.md](https://github.com/Gradiated/grad/blob/main/docs/ARTIFACT_FORMATS.md#router_bundle).

## Configuration, retries, and errors

Configuration resolves in standard order: client options (`grad.NewClient(grad.WithBaseURL(...), grad.WithAPIKey(...), grad.WithProfile(...))`) → `GRADIATED_PROFILE` → `GRADIATED_API_KEY`/`GRADIATED_BASE_URL` → `default` profile from `grad login` → `https://api.gradiated.com`.

Requests retry twice on `408`/`429`/`5xx` with jittered backoff honoring `Retry-After` (reusing one `Idempotency-Key` per `POST`). Redirects leaving the API origin are refused.

Every error unwraps to `*grad.GradError` (`Status`, `Code`, `RequestID`). Match specific errors with `errors.As`:
`*grad.AuthenticationError`, `*grad.PermissionDeniedError`, `*grad.NotFoundError`, `*grad.ConflictError`, `*grad.ValidationError`, `*grad.RateLimitError`, `*grad.QueueLimitError` (never retried), `*grad.FeatureUnavailableError`, `*grad.InferenceUnavailableError`, `*grad.RunFailedError`, `*grad.EvalFailedError`, `*grad.ArtifactImportFailedError`, `*grad.TrainerOpError`, `grad.ErrChecksumMismatch`, and `grad.ErrPaginationLoop`.
