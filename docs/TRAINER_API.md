# Trainer API

A **trainer** is a LoRA on one GPU worker that a client drives op by op: send batches, choose a loss, step the optimizer, sample from the current weights, save and export. It is the building block for custom training loops (and, later, `GRPORecipe`). Recipes and trainers share one engine (`server/trainer/grad_trainer/engine.py`), so `SFTRecipe` and a hand-written cross-entropy loop give the same per-step losses (`tests/test_engine.py`, the parity test).

Nothing new is needed to run it: a trainer is a job of kind `trainer` on the one Postgres queue, served by the GPU workers that serve train jobs, and its checkpoints and artifacts are the same registries runs use. Self-hosted parity holds (Postgres and S3 only).

Status: phase 1 (`cross_entropy` and `linear` losses, `forward`, `optim_step`, `sample`, `save_state`, `export`, `render`) and phase 2 (`importance_sampling`, `ppo`, `cispo`, `dro`, and `stable_reinforce` RL losses with `temperature`, per-step `entropy` and `clip_fraction` diagnostics, `mode: "sample"` decoupled sampling clients, calibrated `lr="auto"` on `optim_step`, `top_k` / `top_logprobs` / `prompt_logprobs` on `sample`, checkpoint TTLs + `PATCH /v1/checkpoints/{id}` and `save_state(metadata=...)`, `console_url` deep-links, sampled-token usage accounting, snapshots and the sample lane, `ops/wait`, `continue` prompts with per-family assistant parsing, client-side environments and agent evals — see [docs/ENVIRONMENTS.md](ENVIRONMENTS.md)). Phase 3 adds `GRPORecipe` on the same primitives. See [Later](#later).

## Quick look

```python
from grad import Grad, losses, optim

client = Grad()
with client.trainers.create(model="qwen/qwen3-8b", max_cost_usd=20) as trainer:
    fb = trainer.forward_backward(batch, loss=losses.CrossEntropy())  # a Future, queued
    trainer.optim_step(optim.AdamW(lr=5e-4))                          # queued right behind it
    print(fb.result().loss)                                           # waits once
    ckpt = trainer.save_state().result()
    artifact = trainer.export("my-lora").result()
```

## Wire API

Public routes need `runs:write` (writes) or `runs:read` (reads): a trainer is an interactive run, so Cloud roles and existing keys need no new scope. Every request and response is in `spec/openapi.yaml` (tag `Trainers`); the four SDKs have generated transports for all of it.

### Trainers

| Route | What it does |
| --- | --- |
| `POST /v1/trainers` | Create. Exactly one of `model` (a trainable causal-LM catalog id, or any catalog LLM when `mode: "sample"`), `from_artifact` (a `peft_lora` artifact: its weights, a fresh optimizer) or `from_checkpoint` (a trainer's saved state: weights, AdamW state, pending gradients, step; returns `410 checkpoint_expired` if the checkpoint expired). Also `mode` (`"train"` default, or `"sample"` for a decoupled sample-only session with no optimizer/gradient buffers and higher vLLM KV headroom), `adapter` (`{kind: "lora", rank: 32, alpha: 32, train_multimodal_projector?: false}`; refused with `from_artifact` or `from_checkpoint`; setting `train_multimodal_projector: true` on a text-only model fails `422 unsupported_modality`, adapts only the vision/audio-to-language projector/merger linear layers alongside decoder layers while keeping encoder backbones frozen, and automatically falls back from `GRAD_SAMPLER=auto` to `HFSampler`), `max_cost_usd` (required, a hard cap), `idle_timeout_s` (300; 30 to 900), `autosave_every` (1 to 1,000,000; save the state every N optimizer steps), `max_snapshots` (4; 1 to 8), `snapshot_ttl_s` (600; 30 to 86400), `checkpoint_ttl_s` (optional, 300 to 7,776,000; TTL for automatic `autosave` and `park` checkpoints), `name`, `Idempotency-Key`. Answers `202` with the trainer, `queued`. |
| `GET /v1/trainers`, `GET /v1/trainers/{id}` | List (newest first, `?q=`) and get. |
| `POST /v1/trainers/{id}/close` | Idempotent. Runs the ops already submitted (both train and sample lanes), saves the final state as a permanent checkpoint (`expires_at: null`, skipped in `mode: "sample"`) and releases the GPU (a queued or parked trainer with no pending ops closes at once without a new save, so one that never loaded has no checkpoint). `{"abort": true}` fails the ops the worker has not taken yet (`trainer_closed`) instead; the ones it took (the op it runs and the one it prefetched) finish and report normally, since the final state includes them. |
| `PATCH /v1/checkpoints/{id}` | Update an active checkpoint's TTL (`ttl_s`: `300..7776000` s from now, or `null` to make it permanent) and/or replacement user `metadata` (JSON object ≤16 KiB serialized UTF-8). Returns `404 checkpoint_not_found` if missing or `410 checkpoint_expired` if expired. |

`Trainer`: `id` (`trn_…`), `name`, `model`, `modalities` (`["text"]`, `["text", "image"]`, or `["text", "image", "audio"]`), `mode` (`train | sample`), `adapter`, `status` (`queued | loading | ready | parked | closed | failed`), `closing` (bool), `step` (optimizer steps), `next_seq` (the seq the next train-lane op must carry), `pending_ops` (train lane), `sample_queue {queued, running}`, `max_snapshots`, `snapshot_ttl_s`, `checkpoint_ttl_s` (nullable), `utilization {train_s, sample_s, ready_s}` (cumulative compute per lane vs ready wall time; busy fraction over a window is `Δ(train_s + sample_s) / Δready_s`), `usage {tokens, prompt_tokens?, sampled_tokens?, cost_usd}`, `max_cost_usd`, `reserved_cost_usd` (the pending ops' worst case), `price_per_million_tokens`, `calibrated_lrs` (`{sft?, rl?, dpo?, ...}` for the base model; `{}` when uncalibrated), `idle_timeout_s`, `max_seq_len`, `tokenizer {repo, revision}`, `template_revision` and `stop_token_ids` (once a worker has loaded it), `queue_message` (while queued), `from_artifact`, `from_checkpoint`, `last_checkpoint` (the latest saved state), `error`, `created_at`, `closed_at`, `console_url` (when `GRAD_CONSOLE_URL` is configured).

### Ops

Each op POST returns an **Op** at once (the client's future) and the ops of a trainer run strictly in `seq` order:

| Route | Body (besides `seq`) | Result |
| --- | --- | --- |
| `forward_backward` | `data: Datum[]`, `loss`, `temperature 1` | `{loss, loss_sum, weight_sum, metrics: {tokens, trained_tokens, token_accuracy, truncated, …the RL losses' diagnostics}}` |
| `forward` | `data`, `weights: current \| base \| initial \| snapshot:<seq>`, `temperature 1` | `{logprobs: Tensor[], loss, loss_sum, weight_sum, metrics}` (the loss fields when every datum has weights, else null) |
| `optim_step` | `lr` (positive float or `"auto"`), `objective?` (`sft \| rl \| dpo`, default `"sft"` when `lr="auto"`), `beta1 0.9`, `beta2 0.95`, `eps 1e-8`, `weight_decay 0`, `grad_clip_norm 1.0` | `{step, grad_norm, skipped, lr}` (`lr="auto"` resolves server-side from `model.calibrated_lrs[objective]` or fails `422 uncalibrated_model` — never guesses) |
| `sample` | `prompts` (`{tokens, media?}`, `{messages, tools?, thinking?}` or `{continue: {tokens, messages, tools?, thinking?, preserve_thinking?}}`), `num_samples 1`, `max_tokens` (`1..32768`), `temperature 1`, `top_p 1`, `top_k?` (`1..1000`, null/omitted: off), `top_logprobs?` (`0..20`, default 0), `prompt_logprobs?` (bool, default false), `stop?` (up to 16 strings ≤64 chars or token ids), `seed?`, `stream?` (bool, default false — emit live SSE token deltas), `weights?` (`current \| base \| initial \| checkpoint:<id> \| artifact:<id>` — hot-swap compatible LoRA adapters on `mode: "sample"` sessions) | `{results: [{prompt_tokens, prompt_logprobs?, reset, samples: [{tokens, logprobs, top_logprobs?, text, finish_reason, message, parsed}]}]}` |
| `save_state` | `name?`, `ttl_s?` (`300..7776000` or null; omitted/null is permanent), `metadata?` (JSON object ≤16 KiB serialized UTF-8) | `{checkpoint: {id, step, expires_at, metadata}}` |
| `export` | `name?` (default: the trainer's) | `{artifact}`: a `peft_lora` release |
| `render` | `data: MessagesDatum[]` | `{data: [{tokens, weights, truncated, media?}]}`: exactly what a messages datum trains |
| `snapshot` | *(none)* | `{snapshot: {seq, step}}`: freezes a copy of the adapter at this `seq` for sample-lane rollouts and `forward(weights="snapshot:<seq>")` |

`Op`: `id` (`op_…`), `trainer_id`, `lane` (`train | sample`), `seq` (nullable: integer on the train lane, `null` on the sample lane), `snapshot_seq` (integer on sample-lane ops, else `null`), `request_key` (sample-lane idempotency key, else `null`), `type`, `status` (`queued | running | done | failed`), `result` (once done, inline up to 256 KiB), `result_url` (a result over 256 KiB: a presigned GET of its JSON, valid 15 min). Per-token results (`forward`, `sample`, `render`) and every result object are kept 24 h, then the op keeps its status and usage with error `result_expired`; the other results (losses, steps, snapshot, checkpoint and artifact ids) stay with their ops, `error {code, message}`, `usage {tokens, cost_usd}`, `compute_ms` (worker GPU time in milliseconds), `created_at`, `started_at`, `finished_at`.

- `GET /v1/trainers/{id}/ops/{op_id}?wait=<≤30>` long-polls one op.
- `GET /v1/trainers/{id}/ops/{op_id}/stream` (SSE, `runs:read`, `Cache-Control: no-store`, `Last-Event-ID` resume) streams token-by-token `event: delta` frames (`{index, delta_tokens, delta_text, delta_logprobs?, done?}`) for `sample` ops created with `stream: true`, terminating with `event: done` (carrying the final `TrainerOp`) or `event: error`. Streaming snapshot samples are never coalesced so time-to-first-token stays minimal. Exposed as `sample_stream(...)` (Python/Rust), `sampleStream(...)` (TypeScript), and `SampleStream(...)` (Go), and used automatically for live SSE in `SnapshotProxy` (`/v1/chat/completions` and `/v1/messages`).
- `POST /v1/media` (`runs:write` or `datasets:write`, JSON `{kind, mime, data}` or raw binary `image/png`, `image/jpeg`, `image/webp`, `audio/wav`) and `GET /v1/media/{id}` (`runs:read` or `datasets:read`): content-addressed, workspace-isolated multimodal uploads returning a `med_...` id deduplicated by `(workspace_id, sha256)`. Pass uploaded refs as `image_url.url = "grad://media/med_..."`, `input_audio.media_id = "med_..."`, or `MediaItem.media_id = "med_..."` in Trainer API ops to avoid re-sending base64 bytes every turn; workers resolve presigned URLs through a bounded LRU cache. (Immutable dataset records and offline evals require inline `data:` / base64 media payloads; `grad://media/...` and `input_audio.media_id` references in dataset records are rejected synchronously with `422 invalid_media_uri`.)
- `GET /v1/trainers/{id}/ops?after_seq=N&wait=30` returns the finished train-lane ops after `N` in order, waiting for the first: one long-poll resolves every outstanding train future that has finished. Without `after_seq` it lists all ops, newest first.
- `POST /v1/trainers/{id}/ops/wait` (`{ids[≤1024], wait_s ≤ 30}`) returns `{data: [finished ops among ids]}` as soon as at least one is done or failed. The SDKs use it to resolve concurrent sample-lane ops from one poller.
- **Futures in async code.** Python: `await fut` waits without blocking the event loop and `fut.future()` is the op as a `concurrent.futures.Future`; one background long-poll per trainer serves all of them. TypeScript: an `OpFuture` is a `PromiseLike` (`await fut`, `Promise.all`).
- The SDKs wait on the oldest outstanding train future with the list long-poll, and on sample-lane futures with `ops/wait`.

### Snapshots and the sample lane

Rollouts sample from an immutable **snapshot** of the adapter so concurrent multi-turn rollouts can interleave with training ops and coalesce into larger GPU decode batches:

| Route | Body | Answer |
| --- | --- | --- |
| `POST /v1/trainers/{id}/snapshot` | `seq` | `202 Op` (`lane: "train"`, `type: "snapshot"`). Result `{snapshot: {seq, step}}`. |
| `GET /v1/trainers/{id}/snapshots` | | `{data: [Snapshot]}` |
| `DELETE /v1/trainers/{id}/snapshots/{seq}` | | `200 Snapshot`. Idempotent; fails any queued samples on that snapshot (`snapshot_released`). |
| `POST /v1/trainers/{id}/snapshots/{seq}/sample` | `sample` body without `seq`, plus `request_key` (≤128 chars) and `deadline_s` (default 900, ≤3600) | `202 Op` (`lane: "sample"`, `seq: null`). Resending the same `request_key` with the same body answers `200` with the existing op; a different body is `409 request_key_conflict`. |

`Snapshot`: `trainer_id`, `seq`, `step` (`null` while `pending`), `status` (`pending | live | released`), `created_at`, `last_sample_at`, `released_at`.

- **Pipeline without waiting.** A snapshot is usable the instant its `snapshot` op is enqueued (`pending`): sample-lane ops submitted against it wait in the queue until the worker applies the `snapshot` op, then run.
- **No silent eviction.** At most `max_snapshots` (1–8, default 4) snapshots may be `pending` or `live`; creating another returns `409 too_many_snapshots`. Release snapshots explicitly (Python `with trainer.snapshot() as snap:`, TS `try { ... } finally { await snap.release(); }`) or let `snapshot_ttl_s` (default 600 s with no sample) release idle snapshots automatically.
- **Queue cap and deadlines.** At most 1,024 queued plus running sample-lane ops per trainer (`429 sample_queue_full`, `Retry-After: 1`). A queued sample past its `deadline_s` is failed `deadline_exceeded` without running or billing, releasing its budget reservation; expired queued samples never unpark a parked trainer.
- **Safety rules.** Sample-lane work runs under `torch.random.fork_rng`, so sampling never disturbs the train lane's RNG. Weight swaps happen only between ops (never mid-op), leaving accumulated gradients untouched. With `max_snapshots >= 2`, a client can overlap rollouts from snapshot `s_k` while training batch `k`; the off-policy staleness is `trainer.step - snapshot.step` (corrected by `importance_sampling` and `ppo`).
- **Drain and park.** A parked or drained trainer saves live snapshots in its state bundle (`trainer_state/snapshots/<seq>.safetensors`) and restores them on the next worker, requeuing any running sample batch. Idle parking waits until both train and sample lanes are empty.

**Seq.** Every op POST carries a client-assigned `seq`: the trainer's `next_seq`, then one more per op. A resend of the same seq with the same body returns the op it created (`200`, so retries are safe); any other seq is `409 seq_conflict` (its detail names the expected seq). That one field gives idempotency, submission order with concurrent senders, and safety for a custom loss's `forward` → `forward_backward` pair: an op from another sender in between makes the second POST fail instead of computing gradients on other weights. The SDKs assign seqs and send one POST at a time per trainer (POSTs return at once, so pipelining still works). After a POST whose outcome they don't know (a dropped connection, a `KeyboardInterrupt`) or a `seq_conflict`, the next op re-reads `next_seq` first. Two senders that POST the same body at the same seq get the same op: the server can't tell them apart.

### Data

```
Datum = {tokens: Tensor(int32)[T], weights?, coefficients?, sampling_logprobs?, advantages?: Tensor(float32)[T], media?: MediaItem[]}
      | {messages, tools?, train_on: "last" | "all_assistant" = "last", thinking: "auto" | "on" | "off" = "auto"}
MediaItem = {kind: "image" | "audio", mime: "image/png" | "image/jpeg" | "image/webp" | "audio/wav", data?: <base64>, media_id?: "med_..."}
Tensor = {dtype: "int32" | "float32", b64: <little-endian bytes, base64>}
```

- Every per-token array has length T and index `i` means token `i`: `weights[i]` weights predicting `tokens[i]` from `tokens[:i]`, and `logprobs[i]` is that log-probability. Nothing predicts token 0, so `weights[0]` and `coefficients[0]` must be 0 and `logprobs[0]` is 0.
- A messages datum is rendered on the worker with the base's pinned chat template (`templates.py`, with render parity tests) into tokens and weight 1 on the trained assistant tokens. `render` returns exactly those tokens and weights (plus `media` for multimodal inputs).
- **Multimodal vision & audio inputs:** models whose `modalities` include `"image"` (`qwen/qwen3.5-*`, `qwen/qwen3.8-27b`, `qwen/qwen3.6-35b-a3b`, `google/gemma-4-*`) or `"audio"` (`google/gemma-4-e2b-it`, `google/gemma-4-e4b-it`) accept OpenAI content parts (`image_url` with inline `data:image/(png|jpeg|webp);base64,...` URIs up to 5 MiB and `input_audio` with base64 RIFF/WAVE up to 10 MiB, 0.05–30 s, 8–96 kHz, 1–2 ch) inside `user`/`tool` messages, or aligned `MediaItem[]` on raw-token datums/prompts (at most 8 images, 4 audio clips, 8 total media items per datum, and 20 MiB decoded media per op; request body cap 32 MiB). Remote `http(s)://` and `file://` URLs are rejected (`422 invalid_media_uri`), media in `system`/`assistant` turns is rejected (`422 invalid_media_role`), and unsupported modalities or video parts are rejected (`422 unsupported_modality`). `sample` does not echo media base64 back; all four SDKs attach `media` client-side onto sampled prompt results so `Datum.from_sample` / `Datum.from_trajectory` carry media into `forward`, `forward_backward`, and RL/OPD loops automatically.
- Per-token arrays are binary on the wire (4 bytes an element, base64): an RL batch of 32×8K tokens with weights is about 2.7 MB of JSON, where JSON numbers would be about 13 MB. grad-server checks lengths and dtypes from the base64 length and decodes nothing; the worker checks token ids against the vocabulary before any compute.
- `sample` results train exactly with `prompt_tokens + tokens`: never re-render the messages (the SDK's `Datum.from_sample(out.results[i], sample)` builds it).

### Multi-turn rollouts: `continue` prompts

A rollout's next turn is a `continue` prompt: `tokens` is the trajectory so far (the first prompt's tokens, then each sampled turn and the tokens added after it), ending with the last sampled turn's end-of-turn token; `messages` is the whole conversation, ending with the environment's new `tool` or `user` messages. The worker renders `messages` with the pinned template, the generation header and no trained turn (so no training check, like "reasoning with thinking off", can fail mid-rollout), and decodes `tokens` with the special tokens kept. When the render starts with that text, the prompt is `tokens` followed by the rest of the render tokenized: sampled tokens are never re-tokenized (a non-canonical split such as `"hel" + "lo"` stays), and the history is byte for byte what an OpenAI-compatible server renders, so training sees exactly what a deployment does. Otherwise the template rewrote history, and the prompt is the fresh render, with `reset: true`: the trajectory starts a new segment (its earlier segments keep their tokens and train as separate datums). Train on `prompt_tokens + tokens` of every turn; the SDK's trajectory does this.

- **When it resets.** Qwen3 drops reasoning from turns before a new user message (pass `preserve_thinking: true` to keep it). With thinking off, Qwen3 and Gemma 4 reset on every turn: the generation prompt's empty thinking block (Qwen3 `<think>\n\n</think>`, Gemma 4's empty thought channel) is not rendered once the turn is history. Gemma 4 also resets after a tool-calling turn with content, which its template moves after the tool's response. Qwen3.5/3.6/3.8 tool loops extend in both thinking modes. A reset costs a re-prefill of the whole conversation; the result's `reset` lets a runner report `reset_rate`.
- **Only a turn that ended on its end-of-turn token continues** (`<|im_end|>`; Gemma 4's `<turn|>`, or `<|tool_response>` for a tool call): a turn cut by `max_tokens`, a stop string or another end of text ends the rollout, and continuing it is `invalid_continuation` (an op error). The template's turn ends are always among the default stop ids.
- **No room left.** A `continue` clamps `max_tokens` to what fits `max_seq_len` (`finish_reason: length` at the clamp); with no room at all its samples are `context_full` with no tokens. Token prompts answer `422 datum_too_long` when they don't fit; oversized chat prompts fail with op error `invalid_datum`. The budget reserves the trajectory plus the conversation's bound plus `max_tokens`.
- **Parsing.** Every sample has `message`, the reply parsed with the template from its tokens decoded with the special tokens kept (Gemma 4's tool-call and channel markers are special tokens): `content`, `reasoning_content`, and OpenAI-style `tool_calls` with JSON-string `arguments` (Qwen3's JSON calls keep the sampled argument text; Qwen3.5+'s XML parameters are typed with the tools' JSON schema, as vLLM's parser does; Gemma 4's argument syntax is parsed). A malformed call is `parsed: false` with the raw reply as `content`: give it to the environment as text and train on it (it is the policy's mistake). A clean reply's canonical text re-renders to itself, so appending `message` to `messages` extends the trajectory.

Because token alignment and assistant parsing live on the worker, TypeScript, Go, and Rust clients can run exact multi-turn loops without a local chat renderer:

```ts
// Multi-turn rollout on a frozen snapshot in TypeScript (same wire primitives in Go and Rust)
import type { ChatMessage } from "@gradiated/grad";

const snap = trainer.snapshot();
try {
  const messages: ChatMessage[] = [{ role: "user", content: "What is 12 * 7?" }];
  const segments: number[][] = [];
  let tokens: number[] | null = null;
  for (let turn = 0; turn < 4; turn++) {
    const prompt = tokens === null
      ? { messages, tools }
      : { continue: { tokens, messages, tools } };
    const out = await snap.sample([prompt], { maxTokens: 256, temperature: 1.0 });
    const row = out.results[0]!;
    const sample = row.samples[0]!;
    if (tokens === null || row.reset) {
      tokens = [...row.promptTokens, ...sample.tokens];
      segments.push(tokens);
    } else {
      tokens.push(...row.promptTokens.slice(tokens.length), ...sample.tokens);
    }
    const assistant: ChatMessage = sample.parsed ? { ...sample.message } : { role: "assistant", content: sample.text };
    messages.push(assistant);
    if (sample.finishReason !== "stop" || !sample.parsed || !sample.message.toolCalls?.length) break;
    messages.push(...runMyTools(sample.message.toolCalls)); // { role: "tool", toolCallId, content }
  }
} finally {
  await snap.release();
}
```

### Losses

A loss is a weighted sum over tokens, additive over datums: `loss = scale · Σ w·term`.

- `{type: "cross_entropy", scale?}`: `scale · Σ weights · (−logprob)`. `scale` defaults to `1/Σweights` of the call, the mean over trained tokens with 0/1 weights (SFTRecipe's `per_token`). To split one batch across several calls (gradient accumulation), pass `scale = 1/Σweights` of the whole batch to each; with the default, each call is its own mean, so the sum weights every call equally instead of every token. A chat's weights exist only once it is rendered: `render` the whole batch once up front and train on the returned token datums.
- A call whose loss reads no token (all weights or coefficients 0) adds nothing and reports `trained_tokens: 0`.
- `{type: "linear", scale?}`: `scale · Σ coefficients · logprob` (scale 1 by default). It reads token datums' `coefficients`.
- `{type: "importance_sampling", scale?}`: `scale · Σ w · −(r·A)` with `r = exp(logprob − sampling_logprob)`, the off-policy policy gradient. At `r = 1` its gradient is `linear`'s with `coefficients = −A·w`.
- `{type: "ppo", scale?, clip_low 0.2, clip_high 0.2}`: `scale · Σ w · −min(r·A, clip(r, 1 − clip_low, 1 + clip_high)·A)`. A clipped token's gradient is 0. **`ppo` remains the recommended default for async/stale rollouts.**
- `{type: "cispo", scale?, clip_low 0.2, clip_high 0.2}`: clipped importance-sampling policy optimization: `scale · Σ w · −(sg(clip(r, 1 − clip_low, 1 + clip_high)) · A · logprob)`, where `sg(·)` stops gradients through the clamped ratio. Keeps non-zero policy gradient on clipped tokens while bounding the ratio weight; note that `cispo` can be unstable on stale/async off-policy rollouts, so prefer `ppo` unless running near-on-policy.
- `{type: "dro", scale?, beta 0.05}`: direct reward optimization: `scale · Σ w · (−r·A + 0.5 · beta · (logprob − sampling_logprob)²)`. Strictly masked by `w` so observation/prompt tokens (`w = 0`) never contribute to the quadratic penalty.
- `{type: "stable_reinforce", scale?, clip_low 0.2, clip_high 0.28, kl_coef 0.0}`: asymmetric clipped REINFORCE (Clip-Higher default `0.2 / 0.28`): `scale · Σ w · (−min(r·A, clip(r, 1 − clip_low, 1 + clip_high)·A) + kl_coef · (exp(clamp(slp − lp)) − clamp(slp − lp) − 1))`, adding an optional non-negative Schulman k3 KL penalty (`kl_coef` in `[0, 10]`) strictly masked by `w`.

The RL losses read token datums' `weights` (the mask: 0 on prompt and environment tokens, and the weighting), `sampling_logprobs` (a sample's `logprobs`, 0 elsewhere) and `advantages`, and refuse a datum without one (`invalid_datum`). `scale` defaults to `1/Σweights` like cross_entropy. Send `temperature` equal to the sampling temperature (`forward` and `forward_backward` divide the soft-capped logits by it before the log-softmax, the order the sampler applies them), and sample with `top_p` 1 and no `top_k`: a truncated distribution is not what `forward` scores. Their results add, over the tokens they read: `kl_sample_train` (mean of `sampling_logprob − logprob`, k1, which can cancel to about 0), `kl_sample_train_v2` (half the mean square), `sample_train_max_diff`, `entropy` (Monte-Carlo sampled-token entropy `mean(-sampling_logprob)` over masked tokens), `ratio_mean`, `ratio_max` and, for `ppo`, `cispo`, and `stable_reinforce`, `clip_fraction`. With a snapshot and no optimizer step in between they measure numerics only (CPU fp32: under 1e-5); otherwise they mix numerics and staleness, so check numerics on staleness-0 data with `kl_sample_train_v2` or `sample_train_max_diff`. Synchronous PPO with one update per batch has ratios of about 1, so it never clips. The engine accumulates each diagnostic across micro-batches (`Loss.stats`); the reductions are means over the call's trained tokens and maxima.

Every result reports `loss_sum` (`Σ w·term`), `weight_sum` (`Σ w`) and `loss`. Internally `cross_entropy` is `linear` with `coefficients = −weights`. The default `1/Σweights` assumes non-negative weights: with negative ones (unlikelihood terms) pass `scale` yourself, since `Σw` can be near 0 or negative.

A datum whose weights (or coefficients) are all 0, such as an RL group whose advantages are all 0, costs no compute: it is billed with its tokens but never runs through the model, and adds a zero gradient. An `optim_step` after calls that trained nothing is torch's AdamW step on a zero gradient (the moments decay and it counts as a step); only a step with no `forward_backward` since the last is `skipped`.

**Custom losses** (Python, `grad-sdk[torch]`): a `losses.CustomLoss` subclass computes its loss in torch from the per-token log-probs. The SDK calls `forward`, runs `compute()` locally with autograd on the log-probs, and sends `forward_backward(loss=linear)` with the gradient as `coefficients`. No user code runs on GPU workers. The gradient is exact for any loss of the datum tokens' log-probs; it is not for losses of entropy, top-k or other vocabulary-wide outputs (a `linear` variant over other outputs can come later without a new method). Its result's `loss` is your loss's value; `loss_sum` and `weight_sum` are the `linear` surrogate's. A custom step costs a `forward` plus a `forward_backward` (about 1.25–1.33× the FLOPs of one `forward_backward` with gradient checkpointing; both are billed, see [Billing](#billing)) and a client round trip while the GPU waits.

### Weights for `forward` and `sample` hot-swap

On `forward`: `current` (the trained adapter), `base` (the LoRA disabled in place), `initial` (the adapter the trainer started from: a `from_artifact`'s, swapped in place under `no_grad`; a fresh LoRA's is the base), or `snapshot:<seq>` (a live snapshot's frozen adapter, e.g. for `grad.recompute_logprobs` to recompute exact PPO denominators with the trainer's own forward kernel). Reference log-probs need no second model on the GPU: in Python, `grad.with_advantages(groups, ..., kl=grad.KL(trainer, coef=0.05, weights="initial"))` calls `forward` once on the same trainer to add a zero-centered KL penalty to action-token advantages and record `kl_policy_ref` / `kl_policy_ref_v2` in `batch.metrics`. For an SFT→RL stage, `initial` is the SFT adapter, which is the right reference, where `base` would be the raw base model.

On `sample`: defaults to `current`. Warm `mode: "sample"` sessions (`SamplingClient`) also accept `weights: "base" | "initial" | "checkpoint:<id>" | "artifact:<id>"` to hot-swap compatible `peft_lora` or `trainer_state` adapters on the same loaded base model (~200 ms swap via a bounded worker LRU adapter cache, zero cold-start GPU relaunch). The API validates workspace ownership (`404`), checkpoint expiration (`410 checkpoint_expired`), base-model compatibility (`422 incompatible_base_model`), and refuses hot-swap selectors on `mode: "train"` sessions (`422 invalid_weights`).

### On-Policy Distillation (OPD), Prompt Distillation & Self-Distillation (SDFT)

`grad.distillation` (re-exported at top-level `grad`) turns student rollouts into per-token KL-shaped RL batches without adding mandatory dependencies:

- **Teacher scorers (`TeacherScorer` protocol):**
  - `TrainerTeacher(trainer, weights="base" | "initial" | "current" | "snapshot:<seq>" | Snapshot)`: scores student completion tokens via `trainer.forward(...)` (zero extra GPU memory when sharing the student trainer, or using a separate teacher `Trainer`; enforces snapshot-trainer ownership like `grad.KL`).
  - `SnapshotTeacher(snapshot)`: scores via `snapshot.sample(..., max_tokens=1, prompt_logprobs=True)`.
  - `OpenAITeacher(base_url, model, *, api_key=None, timeout_s=60.0)`: scores against any OpenAI-compatible same-tokenizer endpoint (vLLM / SGLang `POST /v1/completions` with `echo=True, max_tokens=0, logprobs=1`) with strict token-length and logprob validation.
- **Advantage computation (`distillation_advantages` / `distillation_advantages_async`):**
  - `mode="reverse_kl"` (default OPD): `a_t = kl_coef * (teacher_lp_t - student_lp_t)`.
  - `mode="forward_kl"`: `a_t = kl_coef * (exp(clamp(teacher_lp_t - student_lp_t, -20, 20)) - 1)`.
  - `mode="jsd"`: `a_t = kl_coef * 0.5 * (log(2) - log(1 + exp(student_lp_t - teacher_lp_t)))`.
  - Supports `clip_kl`, backward `discount`, `reward_weight` blending with external rewards/group advantages, and `teacher_tokens_fn` / `teacher_messages_fn` (scores `[P_teacher, C]` and slices the exact last `len(C)` completion logprobs to align 1-to-1 with student tokens, including multi-turn and multi-segment trajectories).
- **High-level drivers:**
  - `OnPolicyDistiller(student, teacher, ...)` with `.prepare_datums(trajectories)` and `.step(prompts, sample=..., optim=...)`.
  - `PromptDistiller(student, system_prompt=..., teacher_weights="base")` — student rolls out without the long system prompt (or with a short `student_system_prompt`), teacher scores with `system_prompt` prepended to bake prompt instructions into the LoRA.
  - `SelfDistiller(student, hint_fn=..., teacher_weights="initial")` — SDFT: student rolls out on bare prompts while the teacher scores conditioned on `hint_fn(prompt)` (solutions, demonstrations, or rubrics).

See [`examples/on_policy_distillation.py`](../examples/on_policy_distillation.py) and [`examples/README.md`](../examples/README.md) for runnable recipes (including DPO on the Trainer API, RL math, multimodal VLM, and sampler-vs-trainer numerics checks).

## Lifecycle

```
queued ──claim──▶ loading ──ready──▶ ready ──idle──▶ parked ──op──▶ queued …
                                       │ close / cap: token ops refused
                                       ▼
                                     closed           failed (worker lost, load error)
```

- **Placement.** A GPU worker whose kinds include `trainer` (Helm: GPU pools with `kinds: [train, trainer]`; a key that may claim train jobs may claim trainers) claims the job like a run, fits it to its GPU by the catalog's `min_gpu_memory_gb`, loads the base (models cache) and the adapter, reports `ready` and long-polls `POST /v1/trainer-jobs/{id}/ops/next`. Ops wake it through `LISTEN grad_trainers` (one connection per API replica, triggers on op inserts and status changes; a safety re-check every 5 s, every 1 s while the LISTEN connection is down). A trainer waiting to resume claims ahead of new runs.
- **Parking.** After `idle_timeout_s` with no op, the worker saves the state (adapter, AdamW state, the pending gradients and how many calls they sum, RNG, step and the last op applied) as a checkpoint and asks to park. The server parks it under the trainer row's lock only if no op is pending; otherwise the worker keeps the GPU and runs them. A parked trainer holds no GPU and is never billed; the next op makes it claimable and the next claim resumes the parked state, checking it applied exactly the trainer's last op.
- **Drain (SIGTERM, a spot notice) loses nothing.** The running op stops between micro-batches or decode steps (gradient accumulation is atomic per op, so it changed nothing), goes back to the queue, and the trainer parks from the last op boundary (`draining`: released even with ops queued, which wait for the next worker). Past the grace (`GRAD_RECLAIM_GRACE_SECONDS`) the attempt is handed back, which fails the trainer like a worker loss.
- **Worker loss fails loudly.** A lease expiry (kill -9, OOM-kill, host loss) or a hand-back fails the trainer and marks the running and queued ops `trainer_lost`, with `checkpoint_id`, `step` and `last_applied_seq` of the last saved state in the error. It never requeues as another attempt: replaying ops or dropping optimizer steps would train something else. Resume with `from_checkpoint`; `autosave_every` bounds what a loss costs.
- **Ending.** `close` ends it (its final state stays as a checkpoint); after `close(abort)` the worker is told to close as soon as no op is left to take. A parked trainer closes 7 days after its last op (maintenance). The cap does not end it (see [Budget](#budget)).

Every state change of a trainer (an op's enqueue and budget reservation, a result, parking, close) takes the trainer row's `FOR UPDATE` lock, so concurrent submitters, a park and a close never race.

## Budget

`max_cost_usd` is a hard cap. At enqueue, under the row lock, an op that processes tokens reserves its worst case (`spent + reserved + worst ≤ max_cost_usd`, else `409 budget_exceeded` before anything runs); when it finishes the reservation settles to its real tokens. Worst cases: a token datum's T; a chat's UTF-8 bytes plus 64 a message plus 1 KiB (a token is at least one byte of rendered text, so this errs high); `sample` counts `num_samples × (prompt + max_tokens)` a prompt. At the cap, token ops are refused but `optim_step`, `save_state`, `export`, `render` and `close` still work, so nothing trained is lost. On Gradiated Cloud, create checks the balance for `max_cost_usd`, token ops are refused (`403 billing_denied`) while the workspace is out of balance, and a running trainer parks when its heartbeat says so. No worker loads a trainer the workspace can't pay for: at the claim its queued ops fail `billing_denied` and it parks (the next op, once topped up, resumes it). A deleted workspace's trainers are closed with abort.

## Billing

One usage row per op that processed tokens, in the existing ledger and Cloud usage export: `kind: trainer`, `ref_id` the trainer, idempotency key `trainer-usage:<trainer>:<attempt>:<tokens through>`, SKU `train:<model>` at the trainer's pinned price and price version, and the event tag `kind: trainer` (only on these rows). `forward_backward` and `forward` bill every datum token; `sample` bills `num_samples × prompt` plus the generated tokens and records `prompt_tokens` and `sampled_tokens` on `TrainerOp.usage`, `Trainer.usage`, `GET /v1/usage`, and `GET /v1/usage/summary` (`sampled_tokens` breakdown alongside `tokens`). `GET /v1/usage` shows them as `trainer`.

Open for Josh: sampled tokens and `forward` tokens bill at the train rate for now. HF decode at small batch costs far more GPU-seconds per token than training (the design review estimated about 200× at batch 1; see the measurements in the p6 report), and a forward costs about a third of a train step's FLOPs.

## Limits and errors

- A trainer op's body is at most 32 MiB (`413 payload_too_large`: split the batch, passing the whole batch's loss `scale` to each call). Trainer op bodies and worker results wait on their own large-body gate (4 per replica), not the 2-slot one dataset pushes use.
- A token datum (and a token prompt plus `max_tokens`) is at most `max_seq_len` tokens: `min(the base's context, 32768)` (`422 datum_too_long`); chat datums truncate to `max_seq_len` and report `metrics.truncated`, and oversized chat sample prompts fail with op error `invalid_datum`. Colocated `VLLMSampler` caps `max_model_len` to `min(model_max_pos, 32768)` (overridable with `GRAD_VLLM_MAX_MODEL_LEN`) and enables `Qwen3_5ForConditionalGeneration` by default in `DEFAULT_VLLM_ALLOW_ARCHS`. At most 4096 datums an op, 256 chats per `render`, 1024 prompts a sample, 64 samples a prompt, 16 `stop` entries (strings up to 64 characters), `autosave_every` 1 to 1,000,000, and 1,048,576 generated tokens a sample (`prompts × num_samples × max_tokens`, `422 sample_too_large`: the result must fit what a worker can post back).
- Requests and results over 256 KiB are objects in storage (`ws/<ws>/trainers/<id>/ops/…`), never rows: the row keeps the key, and the worker or client fetches them through presigned URLs. A request object is written before the trainer's lock is taken (a slow store never blocks the trainer's other ops, results or close), deleted at once if the op is refused, and deleted when the op finishes; a result object 24 h later; the orphaned-blob sweep and the workspace purge catch the rest.

| Code | Status | When |
| --- | --- | --- |
| `seq_conflict` | 409 | The op's seq isn't the trainer's next (or a resend's body differs). |
| `budget_exceeded` | 409 | The op could pass `max_cost_usd`. |
| `trainer_closed` | 409 | The trainer is closed or closing (an op error too: aborted by `close`). |
| `trainer_failed` | 409 | The trainer failed; see its `error`. |
| `datum_too_long` | 422 | A token datum or token prompt (+ `max_tokens`) is over `max_seq_len`. |
| `invalid_datum` | 422 / op error | A datum lacks what its loss reads, a token id is outside the vocabulary, an index-0 weight isn't 0, or a chat sample prompt exceeds `max_seq_len`. |
| `unknown_field` | 422 | An unrecognized key on a strict request body. |
| `unknown_model`, `artifact_not_trainable`, `checkpoint_not_resumable` | 422 | Create: not a trainable causal LM, not a `peft_lora` artifact, not a trainer's checkpoint. |
| `uncalibrated_model` | 422 | `optim_step` with `lr: "auto"` when the base model has no calibrated learning rate for the requested `objective` (`sft`, `rl`, `dpo`). Pass an explicit numeric `lr` instead. |
| `checkpoint_expired` | 410 | Create with `from_checkpoint` or `PATCH /v1/checkpoints/{id}`: the checkpoint passed its TTL (`ttl_s` or `checkpoint_ttl_s`) and is no longer available. |
| `sample_only_trainer` | 422 | `forward_backward`, `optim_step`, `save_state`, or `export` sent to a `mode: "sample"` trainer (use `sample`, `forward`, `render`, or `snapshot`). |
| `trainer_not_found`, `trainer_op_not_found`, `artifact_not_found`, `checkpoint_not_found` | 404 | No such trainer, op, artifact or checkpoint in the workspace. |
| `queue_limit` | 429 | Create: the workspace's queued-job limit is reached. |
| `payload_too_large` | 413 | An op body over 32 MiB: split the batch. |
| `validation_error` | 422 | A field out of range: more than 4096 datums, 256 render chats, 1024 prompts, 64 samples or 16 stop entries, `max_tokens` over 32768, `idle_timeout_s` outside 30–900, `autosave_every` outside 1–1,000,000, a per-token array whose length isn't T, or `adapter` with `from_artifact`/`from_checkpoint`. |
| `invalid_weights`, `incompatible_base_model` | 422 | `sample` `weights` hot-swap sent to a `mode: "train"` trainer, malformed weights ref, or checkpoint/artifact whose base model does not match the warm sampler's base model. |
| `media_not_found` | 404 | Unknown or cross-workspace `med_...` media reference. |
| `sample_too_large` | 422 | A sample asks for more than 1,048,576 generated tokens (`prompts × num_samples × max_tokens`). |
| `billing_denied` | 403 / op error | Cloud: the workspace is out of balance (a queued op fails with it when no worker may load the trainer). |
| `invalid_result`, `unsupported_completion` | 422 | Worker routes: invalid op result payload or completing a trainer before close / with pending ops. |
| `trainer_lost` | op error | The worker was lost or failed to load/resume; resume from the checkpoint in the error (if any). |
| `op_failed` | op error | The op failed without changing the state (out of GPU memory: send a smaller batch). |
| `result_expired` | op error | A per-token (`forward`, `sample`, `render`) or large (>256 KiB) result was deleted 24 h after its op (the op keeps `status: "done"` and its usage, and carries `error`). |
| `result_too_large` | op error | The worker's result exceeded the server's payload limit (HTTP 413); only that op fails and the trainer keeps serving. |
| `snapshot_not_found` | 404 | Unknown snapshot seq on this trainer. |
| `snapshot_released` | 409 / op error | Snapshot was released (explicitly or after `snapshot_ttl_s`); its queued samples fail loudly. |
| `too_many_snapshots` | 409 | Live plus pending snapshots already at `max_snapshots` (no automatic eviction). |
| `sample_queue_full` | 429 | Sample lane has 1024 queued plus running ops (`Retry-After: 1`). |
| `request_key_conflict` | 409 | Sample-lane `request_key` reused with a different request body. |
| `deadline_exceeded` | op error | Queued sample-lane op passed `deadline_s` before running (unbilled, reservation released; never unparks a trainer). |
| `invalid_continuation` | 422 / op error | `continue.tokens` does not end on the template family's end-of-turn token, or `messages` does not end with a `tool`/`user` turn. |

## Worker protocol

Under `trainer:worker` (`/v1/trainer-jobs/*`, internal): `claim` (kind `trainer`: `trainer` spec, `resume` (the state to resume), `base` (the starting artifact)), `ready` (tokenizer, template, stop ids), `ops/next {after_seq, wait_s}` (takes op `after_seq + 1` and returns `{op, close, samples, snapshots}`; the worker prefetches and pre-renders chats/prompts off the GPU critical path via `TokenizerRenderer`, drops snapshots absent from `snapshots`, and alternates at most one train op and one sample batch per iteration), `samples/claim {max_tokens, gather_ms}` (just-in-time FIFO sample batch grouped by snapshot and generation config; seeded ops run alone), `samples/{op_id}/result` (with `compute_ms` split across batch ops so `utilization.sample_s` matches GPU time), `ops/{seq}/result` (stored once per seq with `compute_ms`, `409 op_out_of_order` out of order, `requeue` on drain; HTTP 413 falls back to `result_too_large` on that single op), `states` (registers a saved state including live snapshots under `trainer_state/snapshots/<seq>/`), `park {checkpoint_id, draining}`, `uploads` and `complete`.

Three layers, each with one job: `LoraEngine` (`engine.py`) is the numerics (forward, forward_backward with a loss strategy from `losses.py` and its `Loss.stats` hook, optim_step, sample via `HFSampler` or colocated `VLLMSampler` with `/dev/shm` LoRA hot-sync and higher VRAM headroom in `mode: "sample"`, snapshots, save/load state) and knows nothing of ops or the wire; `TokenizerRenderer` + `Session` (`session.py`) handle GPU-free chat/prompt/continuation rendering, `Session.run`, and `Session.sample_batch` without HTTP; `serve()` is the worker's dual-lane driver (strict alternation, prefetch rendering, park, drain). Phase 3's in-process `GRPORecipe` driver calls `LoraEngine`, `Session.sample_batch`, and the loss objects directly.

## Departures from the planned SDK shape and the design

The planned SDK pages (`custom-loops.mdx`, `advanced-objectives.mdx`, `environments.mdx`, `evaluations.mdx` on the website) and the design (`trainer-api-design.md`, with its adopted reviews) differ from what ships here:

- **`seq` on every train op** (design review): not in the planned pages. The SDKs assign it.
- **`weights`, not `loss_mask`**, and `Datum`, not `Record` with `token_ids`: honest for float weights and Tinker's name. `Record(messages=...)` still works as a datum in the Python SDK.
- **Losses are weighted sums with `scale`** (design review): the planned pages left normalization open.
- **`linear` reads `Datum.coefficients`**, not coefficients on the loss object (design review): one place validates per-token arrays.
- **`forward(weights=current|base|initial|snapshot:<seq>)`**, not `trainer.evaluate(...)` and not `adapter: true|false`: `initial` is the right reference after a stage transition, and `snapshot:<seq>` recomputes exact off-policy denominators.
- **Snapshots are explicit (`trainer.snapshot()`) and never silently evicted**: `max_snapshots` (default 4) returns `409 too_many_snapshots` when full; release explicitly or via `snapshot_ttl_s`. `trainer.sample()` remains for op-ordered sampling.
- **Parking after 300 s idle**, not "closes after 30 minutes of inactivity": a parked trainer costs nothing and resumes on the next op; it closes 7 days after its last op.
- **`grad_norm` is on the `optim_step` result**, not `fb.result().metrics["grad_norm"]` (it doesn't exist until the step).
- **Status names** are `queued | loading | ready | parked | closed | failed`, not `completed | failed | interrupted`.
- **`adapter`, not `lora`**, on create: the recipes' word and shape (`{kind, rank, alpha}`); no `target_modules` (recipes have none either).
- **`render` is a trainer op** (`POST /v1/trainers/{id}/render`), not the dataset render endpoint: that one estimates tokens in TypeScript; only the worker has the tokenizer.
- **Not shipped yet:** `TensorRef`, `MediaRef`, `heads`, `param_groups`, `WeightAnchor`, `artifacts.merge`, `fit_batch`, `GRPORecipe`, and hosted environment sandboxes / `grad env serve`.
- **AdamW defaults are the recipes'** (`eps 1e-8`, clip 1.0, betas 0.9/0.95), not Tinker's (`eps 1e-12`, no clip), so a hand loop and SFTRecipe agree.
- **`autosave_every` runs synchronously** between ops (it pauses the op loop for the snapshot write and upload), not on the recipes' background snapshot writer: simpler, and a hard loss is rare.
- **Recipe kind of an export is `sft`** (it is a LoRA that continues like an SFT adapter, as uploads and imports record), with `provenance: {source: "trainer", trainer_id}`.
- **Python-only client runtimes:** `CustomLoss` (needs torch) and the client-side `Environment` / `ToolsEnvironment` rollout runner, `with_advantages`, and env-eval runner are Python-only because user environment, tool, and scorer code runs in-process. TypeScript, Go, and Rust have full wire parity for RL losses, datum fields, `temperature`, `Snapshot` + `ops/wait`, `continue` prompts, and env-eval / gate endpoints.
- **`sample` ignores the base's `generation_config.json`**: the request is the whole sampling setup (temperature, top_p, optional top_k, stops), so a checkpoint's repetition penalty, min_p or n-gram ban never skews the distribution away from the logprobs it reports. **Its `logprobs` (and optional `top_logprobs`) are the sampling distribution's** (the soft-capped logits divided by `temperature`, truncated to `top_k` if set, and renormalised over the `top_p` nucleus), a recorded departure from phase 1's raw log-probs at `temperature ≠ 1` so importance ratios match the behaviour policy exactly. `prompt_logprobs` uses the raw model distribution (`temperature = 1.0`, index 0 = `0.0`), matching `forward()`. A seed reproduces the same request (the same prompts in the same order); prompts are batched longest first.

## Later

- **Phase 3:** `GRPORecipe` as a managed loop over `Session` in the worker, `grad env serve`, and multiplexing if idle measurements justify it.
