# `grad` (Go)

Go SDK for `grad`: push datasets, preview and launch fine-tuning runs, stream lifecycle events, evaluate models, download or upload verified artifacts, and drive interactive GPU trainers.

- **Standard library only** - zero external dependencies.
- **Go 1.24+** (`iter.Seq2` for paginated lists and event streams).

```bash
go get github.com/Gradiated/grad/sdks/go@latest
grad login                       # Grad Cloud
```

For a local workspace, skip `grad login` and run the following commands.

```bash
grad --profile local ui --no-open                  # workspace with tiny CPU test models (brew install gradiated/tap/grad)
export GRADIATED_PROFILE=local    # or set GRADIATED_API_KEY (and GRADIATED_BASE_URL)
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
	client := grad.NewClient() // API key from GRADIATED_PROFILE, env vars, or the default profile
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

## Posting agent evaluation outputs

Grad 0.8 checks the thinking settings used for each rollout. When calling
`PostOutputs`, set `Thinking` and `PreserveThinking` on each output to the values
actually used. Setting either field at creation pins both. Every output must
then include both, even for `auto` and `false`. Missing or conflicting settings
return `eval_settings_mismatch` (HTTP 422). Leave both unset at creation only
for legacy workflows. Such evaluations cannot be paired with a pinned baseline.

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

## Use your model in production

Deploy a trained decision model or router on Gradiated Cloud, then call it with a handle typed by your own struct ([docs/production/go.md](https://github.com/Gradiated/grad/blob/main/docs/production/go.md)):

```go
dep, _ := client.Deploy(ctx, run.ID, &grad.DeployOptions{Model: "support-triage"}) // waits, promotes; dep.Status == "serving"

type Triage struct {
	Escalate bool   `json:"escalate" jsonschema_description:"Does this ticket need a human right now?"`
	Category string `json:"category" jsonschema:"enum=billing,enum=technical,enum=account" jsonschema_description:"Which team should handle it?"`
}
triage, _ := grad.Decision[Triage](client, "support-triage")
r, err := triage.Decide(ctx, ticket, nil) // r.Data.Category, r.Answers, r.ID; errors match grad.ErrUnavailable, ...

router := grad.Router[Model](client, "support-router", grad.RouterOptions{}) // Model: a string type with Values()
pick, _ := router.Select(ctx, messages, nil)                                   // fails open; 3 s default timeout
```

`Decide` sends the deployed version's trained wording and checks your struct against its contract first (`grad.ErrContractMismatch`); `triage.Check(ctx)` and `grad check` do the same in CI. Deployed models are served on Gradiated Cloud only.

## Configuration, retries, and errors

Configuration resolves in standard order: client options (`grad.NewClient(grad.WithBaseURL(...), grad.WithAPIKey(...), grad.WithProfile(...))`) → `GRADIATED_PROFILE` → `GRADIATED_API_KEY`/`GRADIATED_BASE_URL` → `default` profile of `$XDG_CONFIG_HOME/gradiated/config.json` → `https://api.gradiated.com`.

The SDK follows the CLI and ignores relative `XDG_CONFIG_HOME` values. Set an absolute path or pass `grad.WithConfigFile` to read API keys from a specific file.

Run `grad login` once and keep `grad` on your PATH. `grad.NewClient()` uses your selected CLI profile for training and evaluation. The SDK caches short-lived grants in memory. The CLI renews the login automatically. Set `GRADIATED_PROFILE` to choose another profile before starting the script.

The Grad CLI shipped in v0.14.0 and earlier cannot provide SDK login credentials. Check `grad --version` and upgrade the CLI on your PATH alongside the SDK. For development builds, use the same revision for both.

Install `grad` in a trusted directory listed on PATH by absolute path. The SDK skips the working directory, its subdirectories and links into that tree. When you run from your home directory or a local filesystem root, subdirectories are allowed unless that directory contains `.git` or `grad.toml`. On Windows the target must be an `.exe` file.

When a grant has 30 seconds or less left, the next request starts a shared background renewal. Requests can keep using that grant until five seconds before expiry, including during a temporary outage. After a temporary failure, the SDK waits five seconds before trying another background renewal. A 401 or an explicit CLI refusal stops reuse immediately. Requests without a usable grant bypass the cooldown and wait for renewal.

A CLI login gives the SDK read and write access to datasets, runs and artifacts. To list data sources, use an API key with `sources:read`.

Explicit API keys, environment keys and saved profile keys take precedence over login. Use `GRADIATED_API_KEY` for CI. A saved credential stays bound to its server. Local stacks still work without a Cloud login. If a local profile selects a CLI login, keep `grad` on PATH or choose a profile without a saved login.

Use a context deadline to bound the entire call, including login. `grad.WithTimeout` applies to each HTTP attempt after login. A positive `generated.WithRequestTimeout` overrides that limit for one call. Both cover response headers and, for JSON, reading the body. Uploads use only the context deadline.

CLI discovery and startup share a 65-second limit. After a timeout, another request can retry while the operating system finishes a stalled lookup. Each process can have up to 16 login workers, including stalled lookups. At capacity, requests can still use a valid cached grant. Requests that need a new grant fail until a worker finishes. A confirmed helper has a separate 65 seconds to save the renewed login. Cancelling a request stops its wait while the shared helper finishes saving the login.

Requests retry twice on `408`/`429`/`5xx` with jittered backoff honoring `Retry-After` (reusing one `Idempotency-Key` per `POST`). Redirects leaving the API origin are refused.

Every error unwraps to `*grad.GradError` (`Status`, `Code`, `RequestID`). Match specific errors with `errors.As`:
`*grad.AuthenticationError`, `*grad.PermissionDeniedError`, `*grad.NotFoundError`, `*grad.ConflictError`, `*grad.ValidationError`, `*grad.RateLimitError`, `*grad.QueueLimitError` (never retried), `*grad.FeatureUnavailableError`, `*grad.InferenceUnavailableError`, `*grad.RunFailedError`, `*grad.EvalFailedError`, `*grad.ArtifactImportFailedError`, `*grad.TrainerOpError`, `grad.ErrChecksumMismatch`, and `grad.ErrPaginationLoop`.
