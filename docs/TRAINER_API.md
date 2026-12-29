# Trainer API

A trainer holds a model on a worker while your code drives the training loop.
In Python, both kinds of trainer share `grad.TrainerSession`. You can wait for readiness,
log metrics, check cost, step the optimizer, save a checkpoint, export weights and close
the session the same way for either model.

| Task | Start | Resume | Model operations |
| --- | --- | --- | --- |
| Language | `trainers.create` | `trainers.resume` | `grad.Trainer` supports token losses, sampling, snapshots and chat endpoints. |
| Embedding | `trainers.create_encoder` | `trainers.resume_encoder` | `grad.EncoderTrainer` supports `embed` and contrastive `forward_backward`. |

`client.trainers.get(id)` and `list()` return the right type for each session.
For example, to embed documents with a trainer you started earlier, use

```python
import grad

trainer = client.trainers.get(trainer_id)
if isinstance(trainer, grad.EncoderTrainer):
    documents = trainer.embed(["Felt chair pads"], input_type="document").result()
```

Use one handle at a time to submit operations. Each handle starts at the sequence
number the server returned when you opened it. HTTP clients can use `task` to choose
operations, `adapter.kind` to see which weights change and `artifact.format` to
choose a loader after export.

Trainers run on the same `grad-server` queue, GPU workers, checkpoint registry, and artifact store as managed recipes - with full self-hosted parity (PostgreSQL + S3, plus optional Valkey/Redis for multi-replica token streaming).

## Quickstart

Every op returns a future immediately and runs strictly in submission order. Pipeline the next op before awaiting `.result()` so the GPU never sits idle:

```python
from grad import Grad, losses, optim

client = Grad()
with client.trainers.create(model="qwen/qwen3-8b", max_cost_usd=20) as trainer:
    fb = trainer.forward_backward(batch, loss=losses.CrossEntropy())  # queued
    trainer.optim_step(optim.AdamW(lr="auto"))                        # queued right behind it
    print(fb.result().loss)                                           # one long-poll
    ckpt = trainer.save_state(ttl_s=86400, metadata={"stage": "sft"}).result().checkpoint
    artifact = trainer.export("my-lora").result().artifact
```

Need a dedicated sampling/scoring worker with no optimizer or gradient memory overhead? Open a **sample-only session** (`mode="sample"`):

```python
with client.open_sampler(model="qwen/qwen3-8b", max_cost_usd=10) as sampler:
    out = sampler.sample([{"messages": [{"role": "user", "content": "Hello"}]}], max_tokens=64).result()
    # Hot-swap any compatible checkpoint or artifact on the same warm GPU
    out2 = sampler.sample(
        [{"messages": [{"role": "user", "content": "Hello"}]}],
        max_tokens=64,
        weights=f"artifact:{artifact.ref}",
    ).result()
```

## Sessions and checkpoints

All trainer endpoints use the standard `runs:write` / `runs:read` scopes (see `spec/openapi.yaml`, tag `Trainers`).

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/trainers` | Create a trainer (`202`, starts `queued`). Specify exactly one of `model`, `from_artifact` (`peft_lora` weights + fresh optimizer), or `from_checkpoint` (weights, AdamW state, pending gradients, and step). |
| `GET /v1/trainers` / `GET /v1/trainers/{id}` | List trainers newest first (`?q=`) or fetch one trainer's status, usage, `calibrated_lrs`, `utilization`, `last_checkpoint`, and `console_url`. |
| `POST /v1/trainers/{id}/close` | Idempotent close. Drains already-submitted train and sample ops, saves a permanent final checkpoint (skipped in `mode: "sample"`), and releases the GPU. Pass `{"abort": true}` to fail queued ops (`trainer_closed`) immediately. |
| `PATCH /v1/checkpoints/{id}` | Update an active checkpoint's `ttl_s` (`300..7776000` s from now, or `null` for permanent) and/or replace user `metadata` (JSON object ≤ 16 KiB). |

### Key creation options (`POST /v1/trainers`)

| Field | Default | Notes |
| --- | --- | --- |
| `mode` | `"train"` | `"train"` for full LoRA training + sampling; `"sample"` for sample-only sessions (no optimizer/gradient buffers, higher KV cache headroom, supports adapter hot-swap). |
| `adapter` | `{kind: "lora", rank: 32, alpha: 32}` | Only with `model` (not `from_artifact` / `from_checkpoint`). Set `train_multimodal_projector: true` on vision/audio bases to also adapt multimodal projector layers. |
| `max_cost_usd` | required | Hard spend cap for the session. |
| `idle_timeout_s` | `300` | Seconds idle (`30..900`) before the trainer automatically checkpoints and parks (releasing the GPU). |
| `autosave_every` | off | Automatically save resumable state every `N` optimizer steps (`1..1,000,000`). |
| `max_snapshots` / `snapshot_ttl_s` | `4` / `600` | Max concurrent live/pending snapshots (`1..8`) and idle auto-release TTL (`30..86400` s). |
| `checkpoint_ttl_s` | permanent | Optional TTL (`300..7776000` s) applied to automatic `autosave` and `park` checkpoints. |

## Operations

Train-lane ops carry a client-assigned monotonic `seq` starting at `trainer.next_seq` (the SDKs assign and synchronize `seq` automatically; resending the same `(seq, body)` is idempotent).

| Op (`POST /v1/trainers/{id}/...`) | Inputs | Result |
| --- | --- | --- |
| `forward_backward` | `data: Datum[]`, `loss`, `temperature=1` | `{loss, loss_sum, weight_sum, metrics}` (includes `tokens`, `trained_tokens`, `token_accuracy`, `truncated`, and RL diagnostics) |
| `forward` | `data`, `weights` (`current \| base \| initial \| snapshot:<seq>`), `temperature=1` | `{logprobs: Tensor[], loss?, loss_sum?, weight_sum?, metrics}` |
| `optim_step` | `lr` (float or `"auto"`), `objective?` (`sft \| rl \| dpo`), `beta1=0.9`, `beta2=0.95`, `eps=1e-8`, `weight_decay=0`, `grad_clip_norm=1.0` | `{step, grad_norm, skipped, lr}`. `lr="auto"` resolves from `model.calibrated_lrs[objective]` (fails `422 uncalibrated_model` if uncalibrated). |
| `sample` | `prompts` (`tokens`, `messages`, or `continue`), `num_samples=1`, `max_tokens`, `temperature=1`, `top_p=1`, `top_k?`, `top_logprobs?` (`0..20`), `prompt_logprobs?`, `stop?`, `seed?`, `stream?`, `weights?` | `{results: [{prompt_tokens, prompt_logprobs?, reset, samples: [{tokens, logprobs, top_logprobs?, text, finish_reason, message, parsed}]}]}` |
| `snapshot` | *(none)* | `{snapshot: {seq, step}}` - freezes the adapter for concurrent sample-lane rollouts and `forward(weights="snapshot:<seq>")`. |
| `save_state` | `name?`, `ttl_s?`, `metadata?` | `{checkpoint: {id, step, expires_at, metadata}}` |
| `export` | `name?` | `{artifact}` - publishes an immutable `peft_lora` artifact. |
| `render` | `data: MessagesDatum[]` | `{data: [{tokens, weights, truncated, media?}]}` - exact tokenization and loss mask used by the worker. |

### Polling and token streaming

- **Batch polling:** `GET /v1/trainers/{id}/ops?after_seq=N&wait=30` resolves all finished train-lane ops in one long-poll; `POST /v1/trainers/{id}/ops/wait` resolves up to 1,024 concurrent sample-lane op IDs in one call. In Python, `await fut` is non-blocking and `fut.future()` exposes a `concurrent.futures.Future`; in TypeScript, `OpFuture` is a `PromiseLike`.
- **Token-by-token SSE streaming:** set `stream: true` on `sample` and consume `GET /v1/trainers/{id}/ops/{op_id}/stream` (`event: delta` chunks ending with `event: done` or `event: error`, with `Last-Event-ID` resume). All four SDKs expose `sample_stream` / `sampleStream` / `SampleStream`.
- **Large results:** results up to 256 KiB return inline; larger results return a 15-minute presigned `result_url` (per-token and large results are retained for 24 hours, after which the op retains its status and usage with error `result_expired`).

## Snapshots and the sample lane

For RL rollouts and concurrent multi-turn generation, take an immutable **snapshot** of the adapter so sample requests interleave cleanly with training ops and coalesce into GPU decode batches:

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/trainers/{id}/snapshot` | Enqueue a snapshot op (`lane: "train"`). Usable immediately as `pending` - sample calls wait until the snapshot lands. |
| `GET /v1/trainers/{id}/snapshots` | List snapshots (`pending`, `live`, `released`). |
| `POST /v1/trainers/{id}/snapshots/{seq}/sample` | Submit a sample-lane op (`seq: null`) with `request_key` (idempotent) and `deadline_s` (default 900, max 3600). |
| `DELETE /v1/trainers/{id}/snapshots/{seq}` | Release a snapshot immediately (fails queued samples on it with `snapshot_released`). |

- **Explicit lifecycle:** up to `max_snapshots` (1–8, default 4) may be live/pending at once (`409 too_many_snapshots` if full; snapshots are never silently evicted). Release explicitly (`with trainer.snapshot() as snap:`) or rely on `snapshot_ttl_s`.
- **Async overlap:** with `max_snapshots >= 2`, roll out batch `k + 1` against `snap` while training batch `k`. Off-policy staleness is `trainer.step - snapshot.step` (handled cleanly by `PPO`).
- **Safety:** sample-lane calls never disturb train-lane RNG or accumulated gradients. Expired queued samples (`deadline_exceeded`) are never billed and never unpark a parked trainer.

## Data formats, multimodal media, and `continue` prompts

### Datums

Send either **chat datums** (rendered on the worker with the base model's pinned chat template) or **token datums** (little-endian base64 `int32`/`float32` tensors):

```text
Datum = {tokens: Tensor(int32)[T], weights?, coefficients?, sampling_logprobs?, advantages?: Tensor(float32)[T], media?: MediaItem[]}
      | {messages, tools?, train_on: "last" | "all_assistant" = "last", thinking: "auto" | "on" | "off" = "auto", reasoning_effort?: "low" | "medium" | "xhigh"}
```

- Every per-token array has length `T`, where index `i` aligns with predicting `tokens[i]` from `tokens[:i]` (index `0` must have weight/coefficient `0` and reports logprob `0`).
- **Train on exact sampled tokens:** always build training datums from `prompt_tokens + sample.tokens` (`Datum.from_sample` / `Datum.from_trajectory`) rather than re-tokenizing text.

### Multimodal vision and audio

On vision bases (`qwen/qwen3.5-*`, `qwen/qwen3.8-27b`, `qwen/qwen3.6-35b-a3b`, `google/gemma-4-*`) and audio bases (`google/gemma-4-e2b-it`, `google/gemma-4-e4b-it`), include OpenAI `image_url` (`data:image/(png|jpeg|webp);base64,...`, ≤ 5 MiB) or `input_audio` (base64 RIFF/WAVE, ≤ 10 MiB, 0.05–30 s, 8–96 kHz, 1–2 ch) parts in `user` or `tool` messages (up to 8 images, 4 audio clips, 8 total items per datum, and 20 MiB decoded media per op).

To avoid resending media bytes on every turn of a multi-turn session, upload once via `POST /v1/media` (returns a content-addressed `med_...` ID) and reference it with `image_url.url = "grad://media/med_..."`, `input_audio.media_id = "med_..."`, or `MediaItem.media_id = "med_..."`. Remote `http(s)://` and `file://` URLs are rejected (`422 invalid_media_uri`).

### Qwen3.8 reasoning effort

With thinking enabled, set `reasoning_effort="low"` to ask Qwen3.8 for brief reasoning.
The template adds no effort instruction at `medium` and uses `xhigh` when omitted.
This setting changes the prompt. Use `max_tokens` to cap generation length.
Other templates ignore valid effort levels.

Use the same effort for dataset previews, training and sampling. Pass `--reasoning-effort low`
with `grad datasets render` or `grad train`, or set `reasoning_effort` on a recipe, chat datum,
sample prompt or endpoint token. A request to either trainer endpoint can override
the token default. Chat accepts `reasoning_effort` and Messages also accepts
`output_config.effort`. These compatibility endpoints map `high` and `max` to `xhigh`,
and `minimal` and `none` to `low`. Use `thinking="off"` to disable thinking.
Keep the effort consistent across turns to preserve the token prefix.

### Multi-turn `continue` prompts

For multi-turn rollouts, pass `{continue: {tokens, messages, tools?, thinking?, preserve_thinking?, reasoning_effort?}}` where `tokens` is the trajectory so far (ending on the model's end-of-turn token) and `messages` appends the new `tool`/`user` turns:

- When the rendered template extends `tokens` byte-for-byte, the worker appends only the new turn tokens - preserving exact sampled token boundaries without re-tokenization.
- When the chat template rewrites history (for example, stripping prior `<think>` blocks unless `preserve_thinking: true` is set, or Gemma 4 reordering tool content), the worker renders fresh and returns `reset: true`, signaling your loop to start a new training segment.
- Each sample returns a template-parsed `message` (`content`, `reasoning_content`, OpenAI-style `tool_calls`) and `parsed: bool`. Malformed tool calls return `parsed: false` with raw text in `content` so you can feed them to your environment and train on the mistake.

Multi-turn snapshot rollouts work in every SDK without a local chat template renderer:

```ts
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
    messages.push(sample.parsed ? { ...sample.message } : { role: "assistant", content: sample.text });
    if (sample.finishReason !== "stop" || !sample.parsed || !sample.message.toolCalls?.length) break;
    messages.push(...runMyTools(sample.message.toolCalls));
  }
} finally {
  await snap.release();
}
```

## Losses

Every loss is an additive weighted sum over tokens: `loss = scale · Σ w · term` (where `scale` defaults to `1 / Σ weights`, except `linear` which defaults to `1`).

| Loss | Formula / Behavior | When to use |
| --- | --- | --- |
| `cross_entropy` | `scale · Σ w · (−logprob)` | Standard SFT and distillation. For exact gradient accumulation across multiple calls, `render` once and pass `scale = 1 / total_weight` to each call. |
| `linear` | `scale · Σ coefficients · logprob` | Custom per-token gradients computed on the client (e.g. DPO or custom objectives in any language). |
| `ppo` | `scale · Σ w · −min(r·A, clip(r, 1−clip_low, 1+clip_high)·A)` (default `0.2 / 0.2`) | **Recommended default for RL**, especially async or stale rollouts. |
| `stable_reinforce` | Asymmetric Clip-Higher (`0.2 / 0.28`) + optional masked Schulman k3 KL penalty (`kl_coef` in `[0, 10]`) | Exploration-heavy RL (math, code) where higher positive clipping prevents entropy collapse. |
| `importance_sampling` | `scale · Σ w · −(r·A)` where `r = exp(logprob − sampling_logprob)` | Pure off-policy policy gradient without clipping. |
| `cispo` | `scale · Σ w · −(sg(clip(r, 1−clip_low, 1+clip_high)) · A · logprob)` | Near-on-policy RL when you want bounded ratio weights without zeroing clipped gradients (prefer `ppo` for stale rollouts). |
| `dro` | `scale · Σ w · (−r·A + 0.5 · beta · (logprob − sampling_logprob)²)` (default `beta=0.05`) | Direct Reward Optimization with strictly masked quadratic KL regularization. |

### RL requirements and diagnostics

- Pass token datums with `weights` (0 on prompt/observation tokens), `sampling_logprobs`, and `advantages`.
- Set `temperature` equal to the sampling temperature, and sample with `top_p=1` and no `top_k` to avoid truncating the sampling distribution.
- The training engine’s built-in Hugging Face sampler uses the same adapter precision as the policy update. Separate sample-only sessions and other backends can use different precision. Check `ratio_mean` and `clip_fraction` before the first update to spot drift.
- RL losses report `kl_sample_train`, `kl_sample_train_v2`, `sample_train_max_diff`, `entropy` (mean `−sampling_logprob`), `ratio_mean`, `ratio_max`, and (for clipped losses) `clip_fraction`.
- Datums with all-zero weights skip model compute (no gradient added). Only an `optim_step` with zero preceding `forward_backward` ops reports `skipped: true`.

### PyTorch `CustomLoss` (Python `grad-sdk[torch]`)

Subclass `losses.CustomLoss` and compute any scalar PyTorch loss from per-token log-probs locally. The SDK runs `forward`, computes gradients via local autograd, and sends `forward_backward(loss=linear)` with exact per-token `coefficients` - no user code ever executes on GPU workers.

## Weight selectors and adapter hot-swap

- **`forward(weights=...)`:** choose `"current"` (trained LoRA), `"base"` (LoRA disabled in place), `"initial"` (starting artifact, ideal reference for SFT → RL), or `"snapshot:<seq>"` (exact denominator recomputation via `grad.recompute_logprobs`). Reference log-probs require no second model on the GPU.
- **`sample(weights=...)`:** on `mode: "sample"` sessions (`SamplingClient`), pass `"base"`, `"initial"`, `"checkpoint:<id>"`, or `"artifact:<id>"` to hot-swap compatible LoRA adapters on the same loaded base model (~200 ms swap, zero cold-start).

## On-policy, prompt, and self-distillation (Python)

`grad.distillation` builds per-token KL-shaped RL batches from student rollouts:

- **Teacher scorers:** `TrainerTeacher(trainer, weights=...)` (zero extra GPU memory when sharing the student trainer), `SnapshotTeacher(snapshot)`, or `OpenAITeacher(base_url, model)` (same-tokenizer vLLM/SGLang `/v1/completions` with `echo=True, logprobs=1`).
- **KL modes:** `reverse_kl` (default OPD), `forward_kl`, and `jsd` - with optional `clip_kl`, backward `discount`, `reward_weight` blending, and `teacher_messages_fn` / `teacher_tokens_fn` for privileged teacher context.
- **Drivers:**
  - `OnPolicyDistiller` - student rolls out, teacher scores completion tokens.
  - `PromptDistiller` - bakes a long `system_prompt` into the LoRA by scoring bare student rollouts under the full system prompt.
  - `SelfDistiller` - SDFT: student rolls out on bare prompts while the teacher conditions on `hint_fn(prompt)` (solutions, rubrics, or demos).

See [`examples/on_policy_distillation.py`](../examples/on_policy_distillation.py) and [`examples/README.md`](../examples/README.md).

## Lifecycle, parking, and recovery

```text
queued ──claim──▶ loading ──ready──▶ ready ──idle──▶ parked ──new op──▶ queued …
                                       │
                                     close
                                       ▼
                                     closed        failed (worker lost / load error)
```

- **Idle parking:** after `idle_timeout_s` with both lanes empty, the trainer saves full state (adapter, AdamW moments, pending gradients, RNG, live snapshots, step) and releases the GPU. Parked trainers incur zero spend and resume transparently on the next op (auto-closing 7 days after the last op).
- **Graceful drain (spot / SIGTERM):** running ops pause cleanly at an op boundary, requeue, and park with zero lost work.
- **Hard worker loss:** a sudden crash (`kill -9`, OOM-kill, host loss) fails the trainer loudly (`trainer_lost`) and returns the `checkpoint_id`, `step`, and `last_applied_seq` of the last saved state so you can resume explicitly with `from_checkpoint`. Configure `autosave_every` to bound worst-case lost steps.

## Budget and billing

`max_cost_usd` is a hard cap enforced before every token-processing op via worst-case reservation, settled to actual tokens upon completion. Once at the cap, token ops fail with `409 budget_exceeded`, while `optim_step`, `save_state`, `export`, `render`, and `close` remain allowed so trained weights are never stranded.

Usage appears in `GET /v1/usage` and `GET /v1/usage/summary` under `kind: "trainer"`, tracking both `tokens` and `sampled_tokens` (`prompt_tokens` + `sampled_tokens` on each sample op).

## Limits and error codes

- **Payload & batch limits:** 32 MiB max op body; `max_seq_len = base_context` (the base model's context length); up to 4,096 datums per op, 256 chats per `render`, 1,024 prompts per `sample`, 64 samples per prompt, 16 `stop` entries (≤ 64 chars each), 1,048,576 max generated tokens per sample (`prompts × num_samples × max_tokens`), and 1,024 active sample-lane ops per trainer.

| Code | HTTP / Scope | Cause |
| --- | --- | --- |
| `seq_conflict` | 409 | Op `seq` does not match `next_seq`, or a resent `seq` has a different body. |
| `budget_exceeded` | 409 | Op's worst-case cost would exceed `max_cost_usd`. |
| `trainer_closed` / `trainer_failed` | 409 / op | Trainer is closed/closing, aborted, or failed. |
| `too_many_snapshots` / `snapshot_released` | 409 / op | Snapshot limit reached, or snapshot was released before sample ran. |
| `request_key_conflict` | 409 | Sample-lane `request_key` reused with a different request body. |
| `checkpoint_expired` | 410 | Referenced checkpoint passed its TTL. |
| `payload_too_large` | 413 | Op body exceeds 32 MiB (split the batch with explicit `scale`). |
| `datum_too_long` / `invalid_datum` | 422 / op | Sequence exceeds `max_seq_len`, missing loss fields, out-of-vocab token, or non-zero index-0 weight. |
| `invalid_continuation` | 422 / op | `continue.tokens` does not end on the model's end-of-turn token, or `messages` does not end on `user`/`tool`. |
| `sample_too_large` | 422 | `prompts × num_samples × max_tokens` exceeds 1,048,576. |
| `uncalibrated_model` | 422 | `lr="auto"` requested on a model without a calibrated LR for `objective`. |
| `sample_only_trainer` | 422 | Training/export op sent to a `mode: "sample"` session. |
| `invalid_weights` / `incompatible_base_model` | 422 | Hot-swap selector used on a `train` session or adapter base mismatch. |
| `unknown_model` / `artifact_not_trainable` / `checkpoint_not_resumable` | 422 | Invalid starting model, artifact format, or checkpoint type. |
| `media_not_found` / `invalid_media_uri` / `unsupported_modality` | 404 / 422 | Unknown `med_...` ID, remote URL, or media sent to an unsupported model/role. |
| `queue_limit` / `sample_queue_full` | 429 | Workspace queued-job limit or 1,024 sample-lane op cap reached. |
| `billing_denied` | 403 / op | Cloud workspace out of balance. |
| `trainer_lost` / `op_failed` / `deadline_exceeded` | op error | Worker lost (resume from error's `checkpoint_id`), GPU OOM/execution error, or sample deadline expired. |
| `result_expired` / `result_too_large` | op error | Per-token/large result expired after 24 h, or worker result exceeded payload limit. |

## Encoder training

Use `EmbeddingRecipe()` for managed training with BGE-small, or set
`model="baai/bge-base-en-v1.5"` for BGE-base. For a custom loop, start an
encoder session. The session owns the weights and AdamW optimizer. Each
backward call uses its own batch of in-batch negatives. Accumulating gradients
across calls does not extend the negative pool.

```python
from grad import Grad, losses, optim

pairs = [
    {"query": "stop my chair scratching the floor", "positive": "felt furniture pads"},
    {"query": "hide scratches in the floor", "positive": "wood scratch repair kit"},
]
with Grad().trainers.create_encoder(max_cost_usd=1) as encoder:
    loss = encoder.forward_backward(pairs, loss=losses.InfoNCE(temp=0.05)).result()
    encoder.optim_step(optim.AdamW(lr=0.00002)).result()
    vectors = encoder.embed([p["query"] for p in pairs]).result().embeddings
    products = encoder.embed([p["positive"] for p in pairs], input_type="document").result().embeddings
    checkpoint = encoder.save_state().result().checkpoint
    artifact = encoder.export("hardware-search").result().artifact
```

For HTTP clients use the same trainer routes with `"task": "embedding"` and
one of `model`, `from_artifact` or `from_checkpoint`. The server checks the task
before billing or idempotent replay. Saved sessions inherit their adapter settings.
Send `data` as pairs or triplets and
`loss={"type":"infonce","temp":0.05}` to `forward_backward`. Send `{"query":"..."}` or `{"document":"..."}` rows in `data` to `forward`.
The ordered `embeddings` use the corresponding prefix saved with the encoder.
For InfoNCE, include at least two documents that remain distinct after tokenization and truncation.
The cap is 512 rows and 1,024 total texts per operation. AdamW uses the model’s
embedding calibration by default. You can also supply a numeric learning rate. Generation, snapshots and chat rendering are unavailable.

Use `resume_encoder(checkpoint, max_cost_usd=1)` to retain optimizer and
pending gradients, or `create_encoder(artifact, max_cost_usd=1)` for a fresh
optimizer. Export writes an independent Sentence Transformers directory.
