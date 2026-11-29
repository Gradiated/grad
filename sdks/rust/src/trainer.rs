//! Trainers driven op by op: [`Trainers::create`] returns a [`TrainerSession`] whose op
//! methods send one POST each (in `seq` order) and return an [`OpFuture`]; awaiting
//! [`OpFuture::result`] long-polls the trainer's finished ops (docs/TRAINER_API.md).

use reqwest::Method;
use serde::de::DeserializeOwned;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use crate::error::{Error, Result};
use crate::models::*;
use crate::resources::Trainers;
use crate::transport::Req;
use crate::util::{check_path_param, encode_segment as seg};
use crate::Client;

// ---------------------------------------------------------------- tensors

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (chunk[0] as u32) << 16
            | (*chunk.get(1).unwrap_or(&0) as u32) << 8
            | *chunk.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(B64[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn b64_decode(text: &str) -> Result<Vec<u8>> {
    let bad = || Error::InvalidInput("a tensor's b64 is not standard base64".into());
    let text = text.trim_end_matches('=');
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.bytes() {
        let v = B64.iter().position(|&b| b == c).ok_or_else(bad)? as u32;
        acc = acc << 6 | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits & 0xff) as u8);
        }
    }
    Ok(out)
}

/// A little-endian int32 tensor of token ids.
pub fn int32_tensor(values: &[i32]) -> Tensor {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Tensor {
        dtype: TensorDtype::Int32,
        b64: b64_encode(&bytes),
    }
}

/// A little-endian float32 tensor (weights, coefficients, log-probs).
pub fn float32_tensor(values: &[f32]) -> Tensor {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Tensor {
        dtype: TensorDtype::Float32,
        b64: b64_encode(&bytes),
    }
}

fn tensor_words(t: &Tensor, want: TensorDtype) -> Result<Vec<[u8; 4]>> {
    if t.dtype != want {
        return Err(Error::InvalidInput(format!(
            "a {} tensor where {} was expected",
            t.dtype.as_str(),
            want.as_str()
        )));
    }
    let bytes = b64_decode(&t.b64)?;
    if bytes.len() % 4 != 0 {
        return Err(Error::InvalidInput(format!(
            "a {} tensor of {} bytes, not a multiple of 4",
            t.dtype.as_str(),
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect())
}

/// Decodes an int32 tensor.
pub fn decode_int32(t: &Tensor) -> Result<Vec<i32>> {
    Ok(tensor_words(t, TensorDtype::Int32)?
        .into_iter()
        .map(i32::from_le_bytes)
        .collect())
}

/// Decodes a float32 tensor.
pub fn decode_float32(t: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor_words(t, TensorDtype::Float32)?
        .into_iter()
        .map(f32::from_le_bytes)
        .collect())
}

// ---------------------------------------------------------------- data

/// One example: token ids with per-token `weights` (cross-entropy) or `coefficients`
/// (linear), index 0 of both 0; or a chat rendered on the worker with the base's chat
/// template (weight 1 on the trained assistant turns).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Datum {
    pub tokens: Option<Vec<i32>>,
    pub weights: Option<Vec<f32>>,
    pub coefficients: Option<Vec<f32>>,
    pub messages: Option<Vec<ChatMessage>>,
    pub tools: Option<Vec<Value>>,
    /// `last` (the default) or `all_assistant`.
    pub train_on: Option<String>,
    /// `auto` (the default), `on` or `off`.
    pub thinking: Option<String>,
}

impl Datum {
    /// A token datum (add `.weights(...)` or `.coefficients(...)`).
    pub fn tokens(tokens: Vec<i32>) -> Self {
        Datum {
            tokens: Some(tokens),
            ..Default::default()
        }
    }

    /// A chat datum.
    pub fn chat(messages: Vec<ChatMessage>) -> Self {
        Datum {
            messages: Some(messages),
            ..Default::default()
        }
    }

    pub fn weights(mut self, w: Vec<f32>) -> Self {
        self.weights = Some(w);
        self
    }

    pub fn coefficients(mut self, c: Vec<f32>) -> Self {
        self.coefficients = Some(c);
        self
    }

    pub fn train_on(mut self, v: &str) -> Self {
        self.train_on = Some(v.into());
        self
    }

    pub fn thinking(mut self, v: &str) -> Self {
        self.thinking = Some(v.into());
        self
    }

    /// Trains a sample exactly as it was generated: `prompt_tokens + sample.tokens`,
    /// weight 0 on the prompt and 1 on the sample.
    pub fn from_sample(prompt_tokens: &[i32], sample: &Sample) -> Self {
        let tokens: Vec<i32> = prompt_tokens
            .iter()
            .chain(&sample.tokens)
            .copied()
            .collect();
        let mut weights = vec![0.0f32; tokens.len()];
        weights[prompt_tokens.len()..].fill(1.0);
        Datum::tokens(tokens).weights(weights)
    }

    fn chat_wire(&self, keys: &[&str]) -> Value {
        let mut m = Map::new();
        m.insert("messages".into(), json!(self.messages));
        if let Some(t) = &self.tools {
            m.insert("tools".into(), json!(t));
        }
        if keys.contains(&"train_on") {
            if let Some(v) = &self.train_on {
                m.insert("train_on".into(), json!(v));
            }
        }
        if let Some(v) = &self.thinking {
            m.insert("thinking".into(), json!(v));
        }
        Value::Object(m)
    }

    fn wire(&self, i: usize) -> Result<Value> {
        match (&self.messages, &self.tokens) {
            (Some(_), None) => Ok(self.chat_wire(&["train_on"])),
            (None, Some(tokens)) => {
                let mut m = Map::new();
                m.insert("tokens".into(), json!(int32_tensor(tokens)));
                if let Some(w) = &self.weights {
                    m.insert("weights".into(), json!(float32_tensor(w)));
                }
                if let Some(c) = &self.coefficients {
                    m.insert("coefficients".into(), json!(float32_tensor(c)));
                }
                Ok(Value::Object(m))
            }
            _ => Err(Error::InvalidInput(format!(
                "data[{i}] needs exactly one of tokens or messages"
            ))),
        }
    }
}

fn wire_data(data: &[Datum]) -> Result<Vec<Value>> {
    data.iter().enumerate().map(|(i, d)| d.wire(i)).collect()
}

/// What `sample` continues: token ids, or a chat (rendered with its generation header).
#[derive(Debug, Clone, PartialEq)]
pub enum Prompt {
    Tokens(Vec<i32>),
    Chat {
        messages: Vec<ChatMessage>,
        tools: Option<Vec<Value>>,
        thinking: Option<String>,
    },
}

impl Prompt {
    pub fn chat(messages: Vec<ChatMessage>) -> Self {
        Prompt::Chat {
            messages,
            tools: None,
            thinking: None,
        }
    }

    fn wire(&self) -> Value {
        match self {
            Prompt::Tokens(t) => json!({ "tokens": int32_tensor(t) }),
            Prompt::Chat {
                messages,
                tools,
                thinking,
            } => {
                let d = Datum {
                    messages: Some(messages.clone()),
                    tools: tools.clone(),
                    thinking: thinking.clone(),
                    ..Default::default()
                };
                d.chat_wire(&[])
            }
        }
    }
}

// ---------------------------------------------------------------- losses and options

/// A `forward_backward` loss. `scale` `None`: cross-entropy's default is 1 / the call's
/// weight sum (the mean over trained tokens); linear's is 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Loss {
    /// `scale * sum(weights * -logprob)`.
    CrossEntropy { scale: Option<f64> },
    /// `scale * sum(coefficients * logprob)` over token datums' coefficients.
    Linear { scale: Option<f64> },
}

impl Default for Loss {
    fn default() -> Self {
        Loss::CrossEntropy { scale: None }
    }
}

impl Loss {
    fn wire(&self) -> Value {
        let (kind, scale) = match self {
            Loss::CrossEntropy { scale } => ("cross_entropy", scale),
            Loss::Linear { scale } => ("linear", scale),
        };
        let mut m = Map::new();
        m.insert("type".into(), json!(kind));
        if let Some(s) = scale {
            m.insert("scale".into(), json!(s));
        }
        Value::Object(m)
    }
}

/// AdamW for `optim_step`: `AdamW::new(lr)` has the recipes' defaults (betas 0.9/0.95,
/// eps 1e-8, weight decay 0, grad clip norm 1; 0 disables clipping).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamW {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub grad_clip_norm: f64,
}

impl AdamW {
    pub fn new(lr: f64) -> Self {
        AdamW {
            lr,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.0,
            grad_clip_norm: 1.0,
        }
    }
}

/// `sample` options; `SampleOptions::new(max_tokens)` has the defaults (1 sample,
/// temperature 1, top_p 1, the base's stop tokens).
#[derive(Debug, Clone, PartialEq)]
pub struct SampleOptions {
    pub max_tokens: u32,
    pub num_samples: u32,
    pub temperature: f64,
    pub top_p: f64,
    /// Stop strings and token ids (they replace the base's stop tokens).
    pub stop: Option<Vec<Value>>,
    pub seed: Option<u64>,
}

impl SampleOptions {
    pub fn new(max_tokens: u32) -> Self {
        SampleOptions {
            max_tokens,
            num_samples: 1,
            temperature: 1.0,
            top_p: 1.0,
            stop: None,
            seed: None,
        }
    }
}

/// A new trainer's settings (`max_cost_usd` is required; the rest default on the server).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrainerOptions {
    /// A hard cap: an op that could pass it is refused before it runs.
    pub max_cost_usd: f64,
    /// LoRA `(rank, alpha)` (the server's default: 32, 32). Refused on `resume`.
    pub lora: Option<(u32, u32)>,
    /// Park after this long with no op (default 300; 30 to 900).
    pub idle_timeout_s: Option<u32>,
    /// Save the state every N optimizer steps.
    pub autosave_every: Option<u32>,
    pub name: Option<String>,
    /// Your own `Idempotency-Key`, to retry the create across processes.
    pub idempotency_key: Option<String>,
}

impl TrainerOptions {
    pub fn new(max_cost_usd: f64) -> Self {
        TrainerOptions {
            max_cost_usd,
            ..Default::default()
        }
    }

    fn wire(&self, mut body: Map<String, Value>) -> Value {
        body.insert("max_cost_usd".into(), json!(self.max_cost_usd));
        if let Some((rank, alpha)) = self.lora {
            body.insert(
                "adapter".into(),
                json!({ "kind": "lora", "rank": rank, "alpha": alpha }),
            );
        }
        if let Some(v) = self.idle_timeout_s {
            body.insert("idle_timeout_s".into(), json!(v));
        }
        if let Some(v) = self.autosave_every {
            body.insert("autosave_every".into(), json!(v));
        }
        if let Some(v) = &self.name {
            body.insert("name".into(), json!(v));
        }
        Value::Object(body)
    }
}

// ---------------------------------------------------------------- results

/// `forward`: per-datum log-probs (`logprobs[d][i]` predicts token `i`; `[0]` is 0) and
/// the cross-entropy fields when every datum has weights.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardOutput {
    pub logprobs: Vec<Vec<f32>>,
    pub loss: Option<f64>,
    pub loss_sum: Option<f64>,
    pub weight_sum: Option<f64>,
    pub metrics: Option<TrainerLossMetrics>,
}

/// One generated continuation.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub tokens: Vec<i32>,
    pub logprobs: Vec<f32>,
    pub text: String,
    pub finish_reason: String,
}

/// One prompt's tokens (as rendered) and its samples.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleGroup {
    pub prompt_tokens: Vec<i32>,
    pub samples: Vec<Sample>,
}

/// Exactly what a chat datum trains.
#[derive(Debug, Clone, PartialEq)]
pub struct Rendered {
    pub tokens: Vec<i32>,
    pub weights: Vec<f32>,
    pub truncated: bool,
}

/// What an [`OpFuture`] resolves to: decoded from the op's result JSON.
pub trait OpOutput: Sized {
    fn decode(v: Value) -> Result<Self>;
}

fn from_value<T: DeserializeOwned>(v: Value) -> Result<T> {
    serde_json::from_value(v).map_err(|e| Error::Decode {
        method: "GET".into(),
        url: "trainer op result".into(),
        message: e.to_string(),
    })
}

impl OpOutput for ForwardBackwardResult {
    fn decode(v: Value) -> Result<Self> {
        from_value(v)
    }
}

impl OpOutput for OptimStepResult {
    fn decode(v: Value) -> Result<Self> {
        from_value(v)
    }
}

impl OpOutput for SaveStateResult {
    fn decode(v: Value) -> Result<Self> {
        from_value(v)
    }
}

impl OpOutput for ExportResult {
    fn decode(v: Value) -> Result<Self> {
        from_value(v)
    }
}

impl OpOutput for ForwardOutput {
    fn decode(v: Value) -> Result<Self> {
        let r: ForwardResult = from_value(v)?;
        Ok(ForwardOutput {
            logprobs: r
                .logprobs
                .iter()
                .map(decode_float32)
                .collect::<Result<_>>()?,
            loss: r.loss,
            loss_sum: r.loss_sum,
            weight_sum: r.weight_sum,
            metrics: r.metrics,
        })
    }
}

impl OpOutput for Vec<SampleGroup> {
    fn decode(v: Value) -> Result<Self> {
        let r: SampleResult = from_value(v)?;
        r.results
            .iter()
            .map(|g| {
                Ok(SampleGroup {
                    prompt_tokens: decode_int32(&g.prompt_tokens)?,
                    samples: g
                        .samples
                        .iter()
                        .map(|s| {
                            Ok(Sample {
                                tokens: decode_int32(&s.tokens)?,
                                logprobs: decode_float32(&s.logprobs)?,
                                text: s.text.clone(),
                                finish_reason: s.finish_reason.as_str().to_string(),
                            })
                        })
                        .collect::<Result<_>>()?,
                })
            })
            .collect()
    }
}

impl OpOutput for Vec<Rendered> {
    fn decode(v: Value) -> Result<Self> {
        let r: RenderResult = from_value(v)?;
        r.data
            .iter()
            .map(|d| {
                Ok(Rendered {
                    tokens: decode_int32(&d.tokens)?,
                    weights: decode_float32(&d.weights)?,
                    truncated: d.truncated,
                })
            })
            .collect()
    }
}

// ---------------------------------------------------------------- session

const LONG_POLL_S: u32 = 30;
/// Failed long-polls in a row (each already retried by the transport) before a wait gives up.
const MAX_POLL_FAILURES: u32 = 20;
/// How often `close` re-reads the trainer while the server finishes its ops and saves it.
const CLOSE_POLL: Duration = Duration::from_secs(1);

#[derive(Default)]
struct Ops {
    /// Sent and not known finished: seq -> op id (None: created, its answer lost).
    outstanding: BTreeMap<i64, Option<String>>,
    /// Finished ops not read yet.
    finished: HashMap<i64, TrainerOp>,
}

struct Seqs {
    next: i64,
    resync: bool,
}

/// A trainer you drive op by op. Each op method sends its POST (one at a time per session, in
/// `seq` order from the trainer's `next_seq`; retries reuse the seq, so an op never runs twice)
/// and returns an [`OpFuture`] once the server queued it, so queue the next op before
/// awaiting a result. Always [`close`](Self::close) it: that runs the ops already sent, saves
/// the final state and releases the GPU. Derefs to the [`Trainer`] as last read.
pub struct TrainerSession<'c> {
    c: &'c Client,
    trainer: Trainer,
    seqs: tokio::sync::Mutex<Seqs>,
    poll: tokio::sync::Mutex<()>,
    ops: Mutex<Ops>,
    /// The step after the latest optim_step result read (`step()`).
    step: AtomicI64,
}

impl std::ops::Deref for TrainerSession<'_> {
    type Target = Trainer;
    fn deref(&self) -> &Trainer {
        &self.trainer
    }
}

/// A queued op. [`result`](Self::result) waits for it (one long-poll resolves every finished
/// op of the session); a failed op is [`Error::TrainerOp`].
pub struct OpFuture<'s, T> {
    session: &'s TrainerSession<'s>,
    seq: i64,
    _out: PhantomData<T>,
}

impl<'s, T: OpOutput> OpFuture<'s, T> {
    /// The op's `seq`.
    pub fn seq(&self) -> i64 {
        self.seq
    }

    /// Whether a long-poll has already brought this op's result (no request is sent).
    pub fn done(&self) -> bool {
        self.session
            .ops
            .lock()
            .unwrap()
            .finished
            .contains_key(&self.seq)
    }

    /// Waits for the op and decodes its result.
    pub async fn result(self) -> Result<T> {
        let op = self.session.wait(self.seq).await?;
        self.session.output(op).await
    }
}

impl<'c> TrainerSession<'c> {
    pub(crate) fn new(c: &'c Client, trainer: Trainer) -> Self {
        let next = trainer.next_seq.max(1);
        TrainerSession {
            c,
            seqs: tokio::sync::Mutex::new(Seqs {
                next,
                resync: false,
            }),
            poll: tokio::sync::Mutex::new(()),
            ops: Mutex::default(),
            step: AtomicI64::new(trainer.step),
            trainer,
        }
    }

    /// Optimizer steps taken: the trainer's `step` as last read, or the latest `optim_step`
    /// result read since, whichever is later (no `refresh` needed).
    pub fn step(&self) -> i64 {
        self.step.load(Ordering::Relaxed).max(self.trainer.step)
    }

    /// The trainer as last read.
    pub fn trainer(&self) -> &Trainer {
        &self.trainer
    }

    /// Re-reads the trainer (status, step, usage, ...).
    pub async fn refresh(&mut self) -> Result<&Trainer> {
        self.trainer = self.c.trainers().get(&self.trainer.id).await?;
        Ok(&self.trainer)
    }

    /// Adds the gradient of `loss` over `data` to the pending gradients.
    pub async fn forward_backward(
        &self,
        data: &[Datum],
        loss: Loss,
    ) -> Result<OpFuture<'_, ForwardBackwardResult>> {
        self.submit(
            "forward_backward",
            json!({ "data": wire_data(data)?, "loss": loss.wire() }),
        )
        .await
    }

    /// Per-token log-probs under `weights` (`current`, `base` or `initial`); nothing is trained.
    pub async fn forward(
        &self,
        data: &[Datum],
        weights: &str,
    ) -> Result<OpFuture<'_, ForwardOutput>> {
        self.submit(
            "forward",
            json!({ "data": wire_data(data)?, "weights": weights }),
        )
        .await
    }

    /// One AdamW step on the pending gradients.
    pub async fn optim_step(&self, o: AdamW) -> Result<OpFuture<'_, OptimStepResult>> {
        let body = json!({ "lr": o.lr, "beta1": o.beta1, "beta2": o.beta2, "eps": o.eps, "weight_decay": o.weight_decay, "grad_clip_norm": o.grad_clip_norm });
        self.submit("optim_step", body).await
    }

    /// Samples from the current weights, in op order (train one with [`Datum::from_sample`]).
    pub async fn sample(
        &self,
        prompts: &[Prompt],
        o: &SampleOptions,
    ) -> Result<OpFuture<'_, Vec<SampleGroup>>> {
        let mut body = json!({
            "prompts": prompts.iter().map(Prompt::wire).collect::<Vec<_>>(),
            "num_samples": o.num_samples, "max_tokens": o.max_tokens, "temperature": o.temperature, "top_p": o.top_p,
        });
        if let Some(stop) = &o.stop {
            body["stop"] = json!(stop);
        }
        if let Some(seed) = o.seed {
            body["seed"] = json!(seed);
        }
        self.submit("sample", body).await
    }

    /// Saves the full state (weights, AdamW state, pending gradients, step) as a checkpoint
    /// to [`Trainers::resume`] from.
    pub async fn save_state(&self, name: Option<&str>) -> Result<OpFuture<'_, SaveStateResult>> {
        self.submit("save_state", named(name)).await
    }

    /// Exports the current adapter as a `peft_lora` artifact (`None`: the trainer's name).
    pub async fn export(&self, name: Option<&str>) -> Result<OpFuture<'_, ExportResult>> {
        self.submit("export", named(name)).await
    }

    /// Exactly the tokens and weights the worker trains for these chats.
    pub async fn render(&self, chats: &[Datum]) -> Result<OpFuture<'_, Vec<Rendered>>> {
        let data = chats
            .iter()
            .enumerate()
            .map(|(i, d)| match (&d.messages, &d.tokens) {
                (Some(_), None) => Ok(d.chat_wire(&["train_on"])),
                _ => Err(Error::InvalidInput(format!(
                    "render data[{i}] must be a chat"
                ))),
            })
            .collect::<Result<Vec<_>>>()?;
        self.submit("render", json!({ "data": data })).await
    }

    /// Closes the trainer: the server runs the ops already sent, saves the final state
    /// (`last_checkpoint`) and releases the GPU, and this waits until it has (status `closed`
    /// or `failed`). `abort` fails the unfinished ops instead and returns at once. Idempotent;
    /// pending futures still resolve.
    pub async fn close(&mut self, abort: bool) -> Result<&Trainer> {
        // Every op already awaited was sent; wait for one being sent right now.
        drop(self.seqs.lock().await);
        self.trainer = self.c.trainers().close(&self.trainer.id, abort).await?;
        while !abort
            && !matches!(
                self.trainer.status,
                TrainerStatus::Closed | TrainerStatus::Failed
            )
        {
            tokio::time::sleep(CLOSE_POLL).await;
            self.trainer = self.c.trainers().get(&self.trainer.id).await?;
        }
        Ok(&self.trainer)
    }

    fn path(&self, suffix: &str) -> String {
        format!("/v1/trainers/{}/{suffix}", seg(&self.trainer.id))
    }

    async fn submit<T: OpOutput>(&self, kind: &str, mut body: Value) -> Result<OpFuture<'_, T>> {
        let mut seqs = self.seqs.lock().await;
        if seqs.resync {
            seqs.next = self.c.trainers().get(&self.trainer.id).await?.next_seq;
            seqs.resync = false;
        }
        let seq = seqs.next;
        body["seq"] = json!(seq);
        // Until the POST's outcome is known the seq is in doubt: if this future is dropped
        // mid-POST (a timeout, a select!), the next op re-reads next_seq instead of conflicting
        // with an op that may have landed.
        seqs.resync = true;
        let req = || Req::post(self.path(kind)).json(body.clone());
        let sent: Result<TrainerOp> = self.c.t().json(req()).await;
        let op = match sent {
            Ok(op) => op,
            // A definite refusal (4xx other than 408/429): not created, the seq is still free,
            // unless another sender took it (seq_conflict: resync stays set).
            Err(e) if matches!(e.status(), 400..=499) && !matches!(e.status(), 408 | 429) => {
                seqs.resync = e.code() == "seq_conflict";
                return Err(e);
            }
            Err(e @ Error::InvalidInput(_)) => {
                seqs.resync = false;
                return Err(e);
            }
            // No answer: if next_seq moved past the seq, a resend of the same body returns the
            // op (another sender's op at this seq is a 409 instead, never mistaken for ours).
            Err(e) => match self.c.trainers().get(&self.trainer.id).await {
                Ok(t) if t.next_seq > seq => match self.c.t().json(req()).await {
                    Ok(op) => op,
                    Err(_) => return Err(e),
                },
                Ok(_) => {
                    seqs.resync = false;
                    return Err(e);
                }
                Err(_) => return Err(e),
            },
        };
        seqs.resync = false;
        let id = Some(op.id.clone());
        self.track(seq, op);
        seqs.next = seq + 1;
        let mut ops = self.ops.lock().unwrap();
        if !ops.finished.contains_key(&seq) {
            ops.outstanding.insert(seq, id);
        }
        Ok(OpFuture {
            session: self,
            seq,
            _out: PhantomData,
        })
    }

    fn track(&self, seq: i64, op: TrainerOp) {
        if matches!(op.status, TrainerOpStatus::Done | TrainerOpStatus::Failed) {
            let mut ops = self.ops.lock().unwrap();
            ops.outstanding.remove(&seq);
            ops.finished.insert(seq, op);
        }
    }

    /// Waits until `seq` is finished: one long-poll at a time per session fetches every
    /// finished op after the lowest outstanding one.
    async fn wait(&self, seq: i64) -> Result<TrainerOp> {
        let mut failures = 0u32;
        let mut backoff = Duration::from_millis(500);
        loop {
            if let Some(op) = self.ops.lock().unwrap().finished.remove(&seq) {
                return Ok(op);
            }
            let _turn = self.poll.lock().await;
            let (lowest, lowest_id) = {
                let ops = self.ops.lock().unwrap();
                if ops.finished.contains_key(&seq) {
                    continue;
                }
                match ops.outstanding.iter().next() {
                    Some((s, id)) => (*s, id.clone()),
                    None => {
                        return Err(Error::InvalidInput(format!(
                            "trainer op seq {seq} was already read"
                        )))
                    }
                }
            };
            let target_id = if lowest == seq {
                None
            } else {
                self.ops
                    .lock()
                    .unwrap()
                    .outstanding
                    .get(&seq)
                    .cloned()
                    .flatten()
            };
            let polled = match target_id {
                Some(id) => self.poll_target(lowest, &id).await,
                None => self.poll_once(lowest, lowest_id).await,
            };
            match polled {
                Ok(()) => {
                    failures = 0;
                    backoff = Duration::from_millis(500);
                }
                Err(e) if e.is_transient() && failures + 1 < MAX_POLL_FAILURES => {
                    failures += 1;
                    tokio::time::sleep(backoff).await;
                    backoff = (backoff * 2).min(Duration::from_secs(10));
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Waits on op `seq` itself when an earlier one is still outstanding: its own long-poll,
    /// then one listing (no wait) brings every op before it (they run in seq order). Waiting on
    /// the listing instead would cost one request per op that finishes first.
    async fn poll_target(&self, lowest: i64, id: &str) -> Result<()> {
        check_path_param("op id", id)?;
        let op: TrainerOp = self
            .c
            .t()
            .json(Req::get(self.path(&format!("ops/{}", seg(id)))).param("wait", LONG_POLL_S))
            .await?;
        if !matches!(op.status, TrainerOpStatus::Done | TrainerOpStatus::Failed) {
            return Ok(());
        }
        let page: Page<TrainerOp> = self
            .c
            .t()
            .json(
                Req::get(self.path("ops"))
                    .param("after_seq", lowest - 1)
                    .param("limit", LIST_TRAINER_OPS_LIMIT_MAX),
            )
            .await?;
        let mut ops = self.ops.lock().unwrap();
        for done in page.data.into_iter().chain([op]) {
            if matches!(done.status, TrainerOpStatus::Done | TrainerOpStatus::Failed)
                && ops.outstanding.remove(&done.seq.unwrap_or(0)).is_some()
            {
                ops.finished.insert(done.seq.unwrap_or(0), done);
            }
        }
        Ok(())
    }

    async fn poll_once(&self, lowest: i64, lowest_id: Option<String>) -> Result<()> {
        let page: Page<TrainerOp> = self
            .c
            .t()
            .json(
                Req::get(self.path("ops"))
                    .param("after_seq", lowest - 1)
                    .param("wait", LONG_POLL_S)
                    .param("limit", LIST_TRAINER_OPS_LIMIT_MAX),
            )
            .await?;
        let empty = page.data.is_empty();
        for op in page.data {
            if matches!(op.status, TrainerOpStatus::Done | TrainerOpStatus::Failed) {
                let mut ops = self.ops.lock().unwrap();
                if ops.outstanding.remove(&op.seq.unwrap_or(0)).is_some() {
                    ops.finished.insert(op.seq.unwrap_or(0), op);
                }
            }
        }
        if empty {
            // A long-poll that answered empty at once (a proxy, an old server) must not spin.
            tokio::time::sleep(Duration::from_millis(250)).await;
            return Ok(());
        }
        if !self.ops.lock().unwrap().outstanding.contains_key(&lowest) {
            return Ok(());
        }
        // Finished ops after a still-running one (an abort fails the queued ones first): the
        // listing would answer at once from now on, so wait on the lowest op itself.
        let Some(id) = lowest_id else {
            tokio::time::sleep(Duration::from_secs(1)).await;
            return Ok(());
        };
        check_path_param("op id", &id)?;
        let op: TrainerOp = self
            .c
            .t()
            .json(Req::get(self.path(&format!("ops/{}", seg(&id)))).param("wait", LONG_POLL_S))
            .await?;
        if matches!(op.status, TrainerOpStatus::Done | TrainerOpStatus::Failed) {
            let mut ops = self.ops.lock().unwrap();
            if ops.outstanding.remove(&lowest).is_some() {
                ops.finished.insert(lowest, op);
            }
        }
        Ok(())
    }

    async fn output<T: OpOutput>(&self, op: TrainerOp) -> Result<T> {
        if op.status == TrainerOpStatus::Failed {
            return Err(Error::TrainerOp(Box::new(op)));
        }
        if op.r#type == TrainerOpType::OptimStep {
            if let Some(step) = op
                .result
                .as_ref()
                .and_then(|r| serde_json::to_value(r).ok())
                .and_then(|r| r["step"].as_i64())
            {
                self.step.fetch_max(step, Ordering::Relaxed);
            }
        }
        let raw = match (&op.result, &op.result_url) {
            (Some(r), _) => serde_json::to_value(r).map_err(crate::enc)?,
            (None, Some(url)) => self.fetch_result(&op, url).await?,
            (None, None) => {
                return Err(Error::InvalidInput(format!(
                    "trainer op {} is done without a result; this is a server bug",
                    op.id
                )))
            }
        };
        T::decode(raw)
    }

    /// A large result from its presigned URL, without the API key.
    async fn fetch_result(&self, op: &TrainerOp, url: &str) -> Result<Value> {
        let absolute = url.starts_with("http://") || url.starts_with("https://");
        let mut req = Req::new(
            Method::GET,
            if absolute || url.starts_with('/') {
                url.to_string()
            } else {
                format!("/{url}")
            },
        );
        req.absolute = absolute;
        req.auth = false;
        self.c.t().json(req).await.map_err(|e| match e {
            Error::NotFound(_) | Error::PermissionDenied(_) => {
                Error::TrainerOp(Box::new(TrainerOp {
                    status: TrainerOpStatus::Failed,
                    error: Some(TrainerOpError {
                        code: "result_expired".into(),
                        message: "the op's large result is gone (results are kept 24 h)".into(),
                        ..Default::default()
                    }),
                    ..op.clone()
                }))
            }
            e => e,
        })
    }
}

fn named(name: Option<&str>) -> Value {
    match name {
        Some(n) => json!({ "name": n }),
        None => json!({}),
    }
}

impl<'c> Trainers<'c> {
    /// Starts a trainer on `model`: a catalog id (`qwen/qwen3-8b`), or a `peft_lora` artifact
    /// (`name@version`) to keep training with a fresh optimizer. Queued until a GPU worker
    /// loads it; ops can be sent at once.
    pub async fn create(&self, model: &str, o: &TrainerOptions) -> Result<TrainerSession<'c>> {
        let field = if model.contains('@') {
            "from_artifact"
        } else {
            "model"
        };
        let mut m = Map::new();
        m.insert(field.into(), json!(model));
        let t: Trainer = self
            .c
            .t()
            .json(
                Req::post("/v1/trainers")
                    .key(o.idempotency_key.as_deref())
                    .json(o.wire(m)),
            )
            .await?;
        Ok(TrainerSession::new(self.c, t))
    }

    /// A new trainer from a saved state (`save_state`, an autosave, or a lost trainer's
    /// checkpoint): weights, AdamW state, pending gradients and step.
    pub async fn resume(&self, checkpoint: &str, o: &TrainerOptions) -> Result<TrainerSession<'c>> {
        if o.lora.is_some() {
            return Err(Error::InvalidInput(
                "a resumed trainer keeps its checkpoint's adapter; lora is refused".into(),
            ));
        }
        let mut m = Map::new();
        m.insert("from_checkpoint".into(), json!(checkpoint));
        let t: Trainer = self
            .c
            .t()
            .json(
                Req::post("/v1/trainers")
                    .key(o.idempotency_key.as_deref())
                    .json(o.wire(m)),
            )
            .await?;
        Ok(TrainerSession::new(self.c, t))
    }

    /// Drives an existing trainer (another process's, or one from `list`).
    pub async fn session(&self, id: &str) -> Result<TrainerSession<'c>> {
        Ok(TrainerSession::new(self.c, self.get(id).await?))
    }
}
