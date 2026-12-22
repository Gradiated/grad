//! Trainers driven op by op: [`Trainers::create`] returns a [`TrainerSession`] whose op
//! methods send one POST each (in `seq` order) and return an [`OpFuture`]; awaiting
//! [`OpFuture::result`] long-polls the trainer's finished ops (docs/TRAINER_API.md).

use reqwest::Method;
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::marker::PhantomData;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use crate::error::{Error, Result};
use crate::models::*;
use crate::resources::Trainers;
use crate::sse::SseParser;
use crate::transport::{Deadline, Req};
use crate::util::{check_path_param, encode_segment as seg, random_hex};
use crate::Client;

/// A snapshot as the server has it (`seq`, `step`, `status`, timestamps).
pub type SnapshotInfo = crate::generated::Snapshot;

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

// ---------------------------------------------------------------- multimodal helpers

fn sniff_image_mime(bytes: &[u8]) -> Option<MediaItemMime> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        return Some(MediaItemMime::ImagePng);
    }
    if bytes.len() >= 3 && &bytes[..3] == b"\xff\xd8\xff" {
        return Some(MediaItemMime::ImageJpeg);
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some(MediaItemMime::ImageWebp);
    }
    None
}

fn normalize_image_mime(raw: &str) -> Result<MediaItemMime> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "image/png" => Ok(MediaItemMime::ImagePng),
        "image/jpeg" | "image/jpg" => Ok(MediaItemMime::ImageJpeg),
        "image/webp" => Ok(MediaItemMime::ImageWebp),
        other => Err(Error::InvalidInput(format!(
            "unsupported image MIME type '{other}'; expected image/png, image/jpeg, or image/webp"
        ))),
    }
}

fn is_wav_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

/// Builds an OpenAI-compatible `image_url` content part from PNG, JPEG, or WebP bytes.
/// Auto-detects the MIME type from magic bytes when `mime` is `None`.
pub fn image_part(bytes: &[u8], mime: Option<&str>) -> Result<Value> {
    if bytes.is_empty() {
        return Err(Error::InvalidInput("image bytes must be non-empty".into()));
    }
    let resolved = match mime {
        Some(m) => normalize_image_mime(m)?,
        None => sniff_image_mime(bytes).ok_or_else(|| {
            Error::InvalidInput(
                "could not detect image format from magic bytes; expected PNG, JPEG, or WebP"
                    .into(),
            )
        })?,
    };
    let uri = format!("data:{};base64,{}", resolved.as_str(), b64_encode(bytes));
    Ok(json!({ "type": "image_url", "image_url": { "url": uri } }))
}

/// Reads a local PNG, JPEG, or WebP file and returns an OpenAI-compatible `image_url` content part.
pub fn image_part_from_file(path: impl AsRef<Path>, mime: Option<&str>) -> Result<Value> {
    let bytes = std::fs::read(path.as_ref()).map_err(|e| {
        Error::InvalidInput(format!(
            "failed to read image {}: {e}",
            path.as_ref().display()
        ))
    })?;
    image_part(&bytes, mime)
}

/// Builds an OpenAI-compatible `input_audio` WAV content part from RIFF/WAVE bytes.
pub fn audio_part(bytes: &[u8]) -> Result<Value> {
    if !is_wav_bytes(bytes) {
        return Err(Error::InvalidInput(
            "audio bytes must be a valid RIFF/WAVE (.wav) file".into(),
        ));
    }
    Ok(json!({
        "type": "input_audio",
        "input_audio": { "data": b64_encode(bytes), "format": "wav" }
    }))
}

/// Reads a local RIFF/WAVE file and returns an OpenAI-compatible `input_audio` content part.
pub fn audio_part_from_file(path: impl AsRef<Path>) -> Result<Value> {
    let bytes = std::fs::read(path.as_ref()).map_err(|e| {
        Error::InvalidInput(format!(
            "failed to read audio {}: {e}",
            path.as_ref().display()
        ))
    })?;
    audio_part(&bytes)
}

pub(crate) fn prepare_media_upload(
    bytes: &[u8],
    mime: Option<&str>,
) -> Result<(MediaItemKind, MediaItemMime, String)> {
    if bytes.is_empty() {
        return Err(Error::InvalidInput("media bytes must be non-empty".into()));
    }
    let is_wav_mime = mime
        .map(|m| m.trim().eq_ignore_ascii_case("audio/wav"))
        .unwrap_or(false);
    if is_wav_mime || (mime.is_none() && is_wav_bytes(bytes)) {
        if !is_wav_bytes(bytes) {
            return Err(Error::InvalidInput(
                "audio bytes must be a valid RIFF/WAVE (.wav) file".into(),
            ));
        }
        return Ok((
            MediaItemKind::Audio,
            MediaItemMime::AudioWav,
            b64_encode(bytes),
        ));
    }
    let resolved = match mime {
        Some(m) => normalize_image_mime(m)?,
        None => sniff_image_mime(bytes).ok_or_else(|| {
            Error::InvalidInput(
                "could not detect media format from magic bytes; expected PNG, JPEG, WebP, or WAV"
                    .into(),
            )
        })?,
    };
    Ok((MediaItemKind::Image, resolved, b64_encode(bytes)))
}

/// Builds an OpenAI-compatible `image_url` content part referencing an uploaded media id (`med_...`).
pub fn media_image_part(media_id: &str) -> Value {
    json!({
        "type": "image_url",
        "image_url": { "url": format!("grad://media/{media_id}") }
    })
}

/// Builds an OpenAI-compatible `input_audio` content part referencing an uploaded WAV media id (`med_...`).
pub fn media_audio_part(media_id: &str) -> Value {
    json!({
        "type": "input_audio",
        "input_audio": { "media_id": media_id, "format": "wav" }
    })
}

fn is_media_id(s: &str) -> bool {
    let Some(hex) = s.strip_prefix("med_") else {
        return false;
    };
    hex.len() == 24 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn parse_image_data_uri(uri: &str) -> Option<(MediaItemMime, String)> {
    let rest = uri
        .strip_prefix("data:")
        .or_else(|| uri.strip_prefix("DATA:"))?;
    let (header, b64) = rest.split_once(";base64,")?;
    let mime = normalize_image_mime(header).ok()?;
    let data: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
    if data.is_empty() {
        return None;
    }
    Some((mime, data))
}

/// Extracts inline or content-addressed (`grad://media/med_...`, `input_audio.media_id`) [`MediaItem`] payloads from OpenAI chat messages in left-to-right appearance order.
pub fn extract_media(messages: &[ChatMessage]) -> Vec<MediaItem> {
    let mut out = Vec::new();
    for msg in messages {
        let Some(parts) = msg.content.as_ref().and_then(Value::as_array) else {
            continue;
        };
        for part in parts {
            let Some(kind) = part.get("type").and_then(Value::as_str) else {
                continue;
            };
            if kind == "image_url" {
                if let Some(url) = part
                    .get("image_url")
                    .and_then(|v| v.get("url"))
                    .and_then(Value::as_str)
                {
                    let trimmed = url.trim();
                    if let Some(id) = trimmed
                        .strip_prefix("grad://media/")
                        .filter(|id| is_media_id(id))
                    {
                        out.push(MediaItem {
                            kind: MediaItemKind::Image,
                            mime: MediaItemMime::ImagePng,
                            data: None,
                            media_id: Some(id.to_string()),
                        });
                    } else if let Some((mime, data)) = parse_image_data_uri(url) {
                        out.push(MediaItem {
                            kind: MediaItemKind::Image,
                            mime,
                            data: Some(data),
                            media_id: None,
                        });
                    }
                }
            } else if kind == "input_audio" {
                let aud = part.get("input_audio");
                if let Some(id) = aud
                    .and_then(|v| v.get("media_id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|id| is_media_id(id))
                {
                    out.push(MediaItem {
                        kind: MediaItemKind::Audio,
                        mime: MediaItemMime::AudioWav,
                        data: None,
                        media_id: Some(id.to_string()),
                    });
                } else if let Some(raw) = aud.and_then(|v| v.get("data")).and_then(Value::as_str) {
                    let data: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
                    if !data.is_empty() {
                        out.push(MediaItem {
                            kind: MediaItemKind::Audio,
                            mime: MediaItemMime::AudioWav,
                            data: Some(data),
                            media_id: None,
                        });
                    }
                }
            }
        }
    }
    out
}

fn prompt_media_list(prompts: &[Prompt]) -> Vec<Vec<MediaItem>> {
    prompts
        .iter()
        .map(|p| match p {
            Prompt::Tokens(_) => Vec::new(),
            Prompt::TokensWithMedia { media, .. } => media.clone(),
            Prompt::Chat { messages, .. } => extract_media(messages),
            Prompt::Continue { messages, .. } => extract_media(messages),
        })
        .collect()
}

// ---------------------------------------------------------------- data

/// One example: token ids with per-token `weights` (cross-entropy; the RL losses' mask),
/// `coefficients` (linear), `sampling_logprobs` and `advantages` (the RL losses), index 0 of
/// each 0; or a chat rendered on the worker with the base's chat template (weight 1 on the
/// trained assistant turns).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Datum {
    pub tokens: Option<Vec<i32>>,
    pub weights: Option<Vec<f32>>,
    pub coefficients: Option<Vec<f32>>,
    pub sampling_logprobs: Option<Vec<f32>>,
    pub advantages: Option<Vec<f32>>,
    pub ref_logprobs: Option<Vec<f32>>,
    /// Multimodal payloads aligned in left-to-right appearance order with placeholder tokens in `tokens`.
    pub media: Option<Vec<MediaItem>>,
    pub messages: Option<Vec<ChatMessage>>,
    pub tools: Option<Vec<Value>>,
    /// `last` (the default) or `all_assistant`.
    pub train_on: Option<String>,
    /// `auto` (the default), `on` or `off`.
    pub thinking: Option<String>,
    /// `low`, `medium` or `xhigh` (`None` uses the template default).
    pub reasoning_effort: Option<String>,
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

    /// Each token's log-prob when it was sampled (the RL losses' denominator).
    pub fn sampling_logprobs(mut self, v: Vec<f32>) -> Self {
        self.sampling_logprobs = Some(v);
        self
    }

    pub fn advantages(mut self, v: Vec<f32>) -> Self {
        self.advantages = Some(v);
        self
    }

    /// Reference model per-token log-probs (for `kto`, `npo`, and `kl_anchor`).
    pub fn ref_logprobs(mut self, v: Vec<f32>) -> Self {
        self.ref_logprobs = Some(v);
        self
    }

    pub fn media(mut self, media: Vec<MediaItem>) -> Self {
        self.media = if media.is_empty() { None } else { Some(media) };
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

    pub fn reasoning_effort(mut self, v: &str) -> Self {
        self.reasoning_effort = Some(v.into());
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

    /// [`from_sample`](Self::from_sample) for a [`SampleGroup`], preserving client-attached `media`.
    pub fn from_sample_group(group: &SampleGroup, sample: &Sample) -> Self {
        Datum::from_sample(&group.prompt_tokens, sample).media(group.media.clone())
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
        if let Some(v) = &self.reasoning_effort {
            m.insert("reasoning_effort".into(), json!(v));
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
                for (key, values) in [
                    ("coefficients", &self.coefficients),
                    ("sampling_logprobs", &self.sampling_logprobs),
                    ("advantages", &self.advantages),
                    ("ref_logprobs", &self.ref_logprobs),
                ] {
                    if let Some(v) = values {
                        m.insert(key.into(), json!(float32_tensor(v)));
                    }
                }
                if let Some(media) = &self.media {
                    if !media.is_empty() {
                        m.insert("media".into(), json!(media));
                    }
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

/// What `sample` continues: token ids, a chat (rendered with its generation header), or the
/// `Continue` of a multi-turn rollout: the trajectory's `tokens` so far (ending with the last
/// sampled turn) and the whole conversation, ending with the environment's new `tool` or `user`
/// messages. A continue's `prompt_tokens` are `tokens` plus the rendered new turns (or a fresh
/// render with `reset`), so sampled tokens are never re-tokenized.
#[derive(Debug, Clone, PartialEq)]
pub enum Prompt {
    Tokens(Vec<i32>),
    TokensWithMedia {
        tokens: Vec<i32>,
        media: Vec<MediaItem>,
    },
    Chat {
        messages: Vec<ChatMessage>,
        tools: Option<Vec<Value>>,
        thinking: Option<String>,
        reasoning_effort: Option<String>,
    },
    Continue {
        tokens: Vec<i32>,
        messages: Vec<ChatMessage>,
        tools: Option<Vec<Value>>,
        thinking: Option<String>,
        preserve_thinking: bool,
        reasoning_effort: Option<String>,
    },
}

impl Prompt {
    pub fn chat(messages: Vec<ChatMessage>) -> Self {
        Prompt::Chat {
            messages,
            tools: None,
            thinking: None,
            reasoning_effort: None,
        }
    }

    pub fn tokens_with_media(tokens: Vec<i32>, media: Vec<MediaItem>) -> Self {
        Prompt::TokensWithMedia { tokens, media }
    }

    fn wire(&self) -> Value {
        match self {
            Prompt::Tokens(t) => json!({ "tokens": int32_tensor(t) }),
            Prompt::TokensWithMedia { tokens, media } => {
                let mut m = Map::new();
                m.insert("tokens".into(), json!(int32_tensor(tokens)));
                if !media.is_empty() {
                    m.insert("media".into(), json!(media));
                }
                Value::Object(m)
            }
            Prompt::Chat {
                messages,
                tools,
                thinking,
                reasoning_effort,
            } => {
                let d = Datum {
                    messages: Some(messages.clone()),
                    tools: tools.clone(),
                    thinking: thinking.clone(),
                    reasoning_effort: reasoning_effort.clone(),
                    ..Default::default()
                };
                d.chat_wire(&[])
            }
            Prompt::Continue {
                tokens,
                messages,
                tools,
                thinking,
                preserve_thinking,
                reasoning_effort,
            } => {
                let d = Datum {
                    messages: Some(messages.clone()),
                    tools: tools.clone(),
                    thinking: thinking.clone(),
                    reasoning_effort: reasoning_effort.clone(),
                    ..Default::default()
                };
                let mut c = d.chat_wire(&[]);
                c["tokens"] = json!(int32_tensor(tokens));
                if *preserve_thinking {
                    c["preserve_thinking"] = json!(true);
                }
                json!({ "continue": c })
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
    /// RL: `scale * sum(w * -ratio * advantage)`, `ratio = exp(logprob - sampling_logprob)`,
    /// over token datums' weights, sampling_logprobs and advantages.
    ImportanceSampling { scale: Option<f64> },
    /// RL: PPO's clipped surrogate over the same fields (`None` clips: the server's 0.2).
    Ppo {
        scale: Option<f64>,
        clip_low: Option<f64>,
        clip_high: Option<f64>,
    },
    /// RL: clipped importance-sampling policy optimization (`None` clips: the server's 0.2).
    /// Prefer `Ppo` for async/stale rollouts.
    Cispo {
        scale: Option<f64>,
        clip_low: Option<f64>,
        clip_high: Option<f64>,
    },
    /// RL: direct reward optimization with quadratic log-prob regularization strictly masked
    /// by weights (`None` beta: the server's 0.05).
    Dro {
        scale: Option<f64>,
        beta: Option<f64>,
    },
    /// RL: asymmetric clipped REINFORCE (`clip_low` 0.2, `clip_high` 0.28) with optional
    /// non-negative k3 KL penalty (`kl_coef` 0.0).
    StableReinforce {
        scale: Option<f64>,
        clip_low: Option<f64>,
        clip_high: Option<f64>,
        kl_coef: Option<f64>,
    },
    /// Simple Preference Optimization over paired `[chosen_0, rejected_0, ...]` datums
    /// (`beta` default 2.0, `gamma` default 0.5).
    Simpo {
        scale: Option<f64>,
        beta: Option<f64>,
        gamma: Option<f64>,
    },
    /// Odds-Ratio Preference Optimization over paired `[chosen_0, rejected_0, ...]` datums
    /// (`beta` default 0.1).
    Orpo {
        scale: Option<f64>,
        beta: Option<f64>,
    },
    /// Kahneman-Tversky Optimization on unpaired datums with `ref_logprobs` and `+1`/`-1`
    /// `advantages` (`beta` 0.1, `desirable_weight` 1.0, `undesirable_weight` 1.0).
    Kto {
        scale: Option<f64>,
        beta: Option<f64>,
        desirable_weight: Option<f64>,
        undesirable_weight: Option<f64>,
    },
    /// Negative Preference Optimization on forget datums with `ref_logprobs` (`beta` default 0.1).
    Npo {
        scale: Option<f64>,
        beta: Option<f64>,
    },
    /// KL-anchored SFT/retain loss (`cross_entropy + beta * kl(lp, ref_lp)`) with `mode` `"k3"`
    /// (default) or `"mse"`.
    KlAnchor {
        scale: Option<f64>,
        beta: Option<f64>,
        mode: Option<&'static str>,
    },
}

impl Default for Loss {
    fn default() -> Self {
        Loss::CrossEntropy { scale: None }
    }
}

impl Loss {
    fn wire(&self) -> Value {
        let mut m = Map::new();
        let kind = match self {
            Loss::CrossEntropy { scale } => {
                if let Some(v) = scale {
                    m.insert("scale".into(), json!(v));
                }
                "cross_entropy"
            }
            Loss::Linear { scale } => {
                if let Some(v) = scale {
                    m.insert("scale".into(), json!(v));
                }
                "linear"
            }
            Loss::ImportanceSampling { scale } => {
                if let Some(v) = scale {
                    m.insert("scale".into(), json!(v));
                }
                "importance_sampling"
            }
            Loss::Ppo {
                scale,
                clip_low,
                clip_high,
            } => {
                for (k, v) in [
                    ("scale", scale),
                    ("clip_low", clip_low),
                    ("clip_high", clip_high),
                ] {
                    if let Some(val) = v {
                        m.insert(k.into(), json!(val));
                    }
                }
                "ppo"
            }
            Loss::Cispo {
                scale,
                clip_low,
                clip_high,
            } => {
                for (k, v) in [
                    ("scale", scale),
                    ("clip_low", clip_low),
                    ("clip_high", clip_high),
                ] {
                    if let Some(val) = v {
                        m.insert(k.into(), json!(val));
                    }
                }
                "cispo"
            }
            Loss::Dro { scale, beta } => {
                for (k, v) in [("scale", scale), ("beta", beta)] {
                    if let Some(val) = v {
                        m.insert(k.into(), json!(val));
                    }
                }
                "dro"
            }
            Loss::StableReinforce {
                scale,
                clip_low,
                clip_high,
                kl_coef,
            } => {
                for (k, v) in [
                    ("scale", scale),
                    ("clip_low", clip_low),
                    ("clip_high", clip_high),
                    ("kl_coef", kl_coef),
                ] {
                    if let Some(val) = v {
                        m.insert(k.into(), json!(val));
                    }
                }
                "stable_reinforce"
            }
            Loss::Simpo { scale, beta, gamma } => {
                for (k, v) in [("scale", scale), ("beta", beta), ("gamma", gamma)] {
                    if let Some(val) = v {
                        m.insert(k.into(), json!(val));
                    }
                }
                "simpo"
            }
            Loss::Orpo { scale, beta } => {
                for (k, v) in [("scale", scale), ("beta", beta)] {
                    if let Some(val) = v {
                        m.insert(k.into(), json!(val));
                    }
                }
                "orpo"
            }
            Loss::Kto {
                scale,
                beta,
                desirable_weight,
                undesirable_weight,
            } => {
                for (k, v) in [
                    ("scale", scale),
                    ("beta", beta),
                    ("desirable_weight", desirable_weight),
                    ("undesirable_weight", undesirable_weight),
                ] {
                    if let Some(val) = v {
                        m.insert(k.into(), json!(val));
                    }
                }
                "kto"
            }
            Loss::Npo { scale, beta } => {
                for (k, v) in [("scale", scale), ("beta", beta)] {
                    if let Some(val) = v {
                        m.insert(k.into(), json!(val));
                    }
                }
                "npo"
            }
            Loss::KlAnchor { scale, beta, mode } => {
                for (k, v) in [("scale", scale), ("beta", beta)] {
                    if let Some(val) = v {
                        m.insert(k.into(), json!(val));
                    }
                }
                if let Some(val) = mode {
                    m.insert("mode".into(), json!(val));
                }
                "kl_anchor"
            }
        };
        m.insert("type".into(), json!(kind));
        Value::Object(m)
    }

    fn is_rl(&self) -> bool {
        matches!(
            self,
            Loss::ImportanceSampling { .. }
                | Loss::Ppo { .. }
                | Loss::Cispo { .. }
                | Loss::Dro { .. }
                | Loss::StableReinforce { .. }
        )
    }
}

/// `forward_backward_with` and `forward_with` settings: `temperature` divides the logits before
/// the log-softmax (the RL losses need the sampling temperature; they send 1 when it is `None`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OpOptions {
    pub temperature: Option<f64>,
}

/// A snapshot sample's settings: the `sample` options plus its `request_key` (default: random;
/// a resend with it returns the same op) and `deadline_s` (default 900: queued longer, the
/// sample fails `deadline_exceeded`, unrun and unbilled).
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotSampleOptions {
    pub sample: SampleOptions,
    pub request_key: Option<String>,
    pub deadline_s: Option<u32>,
}

impl SnapshotSampleOptions {
    pub fn new(max_tokens: u32) -> Self {
        SnapshotSampleOptions {
            sample: SampleOptions::new(max_tokens),
            request_key: None,
            deadline_s: None,
        }
    }
}

/// AdamW for `optim_step`: `AdamW::new(lr)` or `AdamW::auto(objective)` has the recipes' defaults
/// (betas 0.9/0.95, eps 1e-8, weight decay 0, grad clip norm 1; 0 disables clipping).
#[derive(Debug, Clone, PartialEq)]
pub struct AdamW {
    pub lr: f64,
    /// When true, sends `lr: "auto"` to resolve from the base model's calibrated learning rate.
    pub auto_lr: bool,
    /// Omit for the calibrated embedding rate on encoders or the SFT rate on language models.
    pub objective: Option<String>,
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
            auto_lr: false,
            objective: None,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.0,
            grad_clip_norm: 1.0,
        }
    }

    /// Resolve the learning rate from the base model's calibrated table for `objective`
    /// (`Some("rl")`, `Some("sft")`, `Some("dpo")`). Pass `None` for the trainer default.
    pub fn auto(objective: Option<&str>) -> Self {
        AdamW {
            lr: 0.0,
            auto_lr: true,
            objective: objective.map(str::to_string),
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.0,
            grad_clip_norm: 1.0,
        }
    }
}

/// `sample` options; `SampleOptions::new(max_tokens)` has the defaults (1 sample,
/// temperature 1, top_p 1, top_k None, top_logprobs None, prompt_logprobs false, the base's stop tokens).
#[derive(Debug, Clone, PartialEq)]
pub struct SampleOptions {
    pub max_tokens: u32,
    pub num_samples: u32,
    pub temperature: f64,
    pub top_p: f64,
    /// Keep only the top K tokens before sampling (`None`: disabled).
    pub top_k: Option<u32>,
    /// Number of highest-probability `(token_id, logprob)` pairs to return per generated token (`0` or `None`: omitted).
    pub top_logprobs: Option<u32>,
    /// Return per-prompt-token logprobs under the active weights (index 0 is `0.0`).
    pub prompt_logprobs: bool,
    /// Stop strings and token ids (they replace the base's stop tokens).
    pub stop: Option<Vec<Value>>,
    pub seed: Option<u64>,
    /// Weights selector (`"current"`, `"base"`, `"initial"`, or on `mode: "sample"` sessions `"checkpoint:<id>"` / `"artifact:<id>"`).
    pub weights: Option<String>,
    /// Stream incremental token deltas over `GET /v1/trainers/{id}/ops/{op_id}/stream` (SSE).
    pub stream: bool,
}

impl SampleOptions {
    pub fn new(max_tokens: u32) -> Self {
        SampleOptions {
            max_tokens,
            num_samples: 1,
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            top_logprobs: None,
            prompt_logprobs: false,
            stop: None,
            seed: None,
            weights: None,
            stream: false,
        }
    }
}

/// One streamed token delta from [`SampleStream::next_delta`].
#[derive(Debug, Clone, PartialEq)]
pub struct SampleDelta {
    pub index: usize,
    pub tokens: Vec<i32>,
    pub text: String,
    pub logprobs: Vec<f32>,
    pub done: bool,
    pub seq: i64,
}

/// A new trainer's settings (`max_cost_usd` is required; the rest default on the server).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrainerOptions {
    /// Project name in the active workspace.
    pub project: Option<String>,
    /// A hard cap: an op that could pass it is refused before it runs.
    pub max_cost_usd: f64,
    /// Operating mode (`Train` default, or `Sample` for a sample-only session with no optimizer/grads).
    pub mode: Option<TrainerMode>,
    /// LoRA `(rank, alpha)` (the server's default: 32, 32). Refused on `resume`.
    pub lora: Option<(u32, u32)>,
    /// Also attach LoRA adapters to multimodal-to-language projector/merger linear layers
    /// (multimodal models only; default false). Refused on `resume`.
    pub train_multimodal_projector: Option<bool>,
    /// Park after this long with no op (default 300; 30 to 900).
    pub idle_timeout_s: Option<u32>,
    /// Save the state every N optimizer steps.
    pub autosave_every: Option<u32>,
    /// Maximum concurrent pending or live snapshots (1 to 8; default 4).
    pub max_snapshots: Option<u32>,
    /// Release an idle snapshot after this many seconds without a sample (30 to 86400; default 600).
    pub snapshot_ttl_s: Option<u32>,
    /// TTL in seconds (300 to 7776000) for automatic `autosave` and `park` checkpoints.
    pub checkpoint_ttl_s: Option<u32>,
    /// Optional target optimizer step count for console/TUI progress indicators.
    pub total_steps: Option<i64>,
    pub name: Option<String>,
    /// Your own `Idempotency-Key`, to retry the create across processes.
    pub idempotency_key: Option<String>,
}

/// Options for [`TrainerSession::endpoint`] and [`Snapshot::endpoint`].
#[derive(Debug, Clone, Default)]
pub struct EndpointOptions {
    /// Optional snapshot seq to bind the token to (`None` samples the trainer's live lane).
    pub snapshot_seq: Option<i64>,
    /// Scoped token lifetime in seconds (`60..=86400`, default `3600`).
    pub ttl_s: Option<i64>,
    /// Default thinking mode (`"auto"`, `"on"`, or `"off"`).
    pub thinking: Option<String>,
    /// Default `preserve_thinking` flag on multi-turn continuations.
    pub preserve_thinking: Option<bool>,
    /// Default reasoning effort (`"low"`, `"medium"`, or `"xhigh"`).
    pub reasoning_effort: Option<String>,
}

/// Scoped server-side OpenAI + Anthropic sampling endpoint bound to a trainer or snapshot.
#[derive(Debug, Clone, Deserialize)]
pub struct TrainerEndpoint {
    pub trainer_id: String,
    pub snapshot_seq: Option<i64>,
    pub openai_base_url: String,
    pub anthropic_base_url: String,
    #[serde(rename = "token")]
    pub api_key: String,
    pub expires_at: String,
}

/// One decoded contiguous token segment captured on the trainer's OpenAI/Anthropic endpoint.
#[derive(Debug, Clone)]
pub struct DecodedSessionSegment {
    pub tokens: Vec<i32>,
    pub weights: Vec<f32>,
    pub sampling_logprobs: Vec<f32>,
    pub turn_ids: Vec<i32>,
    pub media: Vec<MediaItem>,
}

/// Token and cost totals for one captured session trajectory.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct SessionTrajectoryUsage {
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cost_usd: f64,
}

/// Token-aligned trajectory captured automatically from OpenAI/Anthropic endpoint turns.
#[derive(Debug, Clone)]
pub struct DecodedSessionTrajectory {
    pub rollout_id: String,
    pub session_id: String,
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub segments: Vec<DecodedSessionSegment>,
    pub turns: i64,
    pub finish_reason: String,
    pub policy: Map<String, Value>,
    pub sampling: Map<String, Value>,
    pub usage: SessionTrajectoryUsage,
    pub metrics: HashMap<String, f64>,
}

#[derive(Deserialize)]
struct WireSessionSegment {
    tokens: Tensor,
    weights: Tensor,
    sampling_logprobs: Tensor,
    turn_ids: Tensor,
    #[serde(default)]
    media: Vec<MediaItem>,
}

#[derive(Deserialize)]
struct WireSessionTrajectory {
    rollout_id: String,
    session_id: String,
    #[serde(default)]
    messages: Vec<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    segments: Vec<WireSessionSegment>,
    turns: i64,
    finish_reason: String,
    #[serde(default)]
    policy: Map<String, Value>,
    #[serde(default)]
    sampling: Map<String, Value>,
    #[serde(default)]
    usage: SessionTrajectoryUsage,
    #[serde(default)]
    metrics: HashMap<String, f64>,
}

#[derive(Deserialize)]
struct WireSessionsResponse {
    data: Vec<WireSessionTrajectory>,
}

#[derive(Deserialize)]
struct WireClearSessionsResponse {
    cleared: i64,
}

fn resolve_endpoint_url(base_url: &str, raw: String) -> String {
    if raw.starts_with("http://") || raw.starts_with("https://") {
        raw
    } else {
        format!("{}{}", base_url.trim_end_matches('/'), raw)
    }
}

fn decode_session_trajectory(w: WireSessionTrajectory) -> Result<DecodedSessionTrajectory> {
    let mut segments = Vec::with_capacity(w.segments.len());
    for s in w.segments {
        segments.push(DecodedSessionSegment {
            tokens: decode_int32(&s.tokens)?,
            weights: decode_float32(&s.weights)?,
            sampling_logprobs: decode_float32(&s.sampling_logprobs)?,
            turn_ids: decode_int32(&s.turn_ids)?,
            media: s.media,
        });
    }
    Ok(DecodedSessionTrajectory {
        rollout_id: w.rollout_id,
        session_id: w.session_id,
        messages: w.messages,
        tools: w.tools,
        segments,
        turns: w.turns,
        finish_reason: w.finish_reason,
        policy: w.policy,
        sampling: w.sampling,
        usage: w.usage,
        metrics: w.metrics,
    })
}

/// Optional settings for [`TrainerSession::save_state_with`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SaveStateOptions {
    pub name: Option<String>,
    /// Optional TTL in seconds (300 to 7776000); `None` keeps this checkpoint permanent.
    pub ttl_s: Option<u32>,
    /// Optional user metadata JSON object (at most 16 KiB serialized UTF-8).
    pub metadata: Option<Map<String, Value>>,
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
        if let Some(mode) = &self.mode {
            body.insert("mode".into(), json!(mode));
        }
        if self.lora.is_some() || self.train_multimodal_projector.is_some() {
            let mut adapter = Map::new();
            adapter.insert("kind".into(), json!("lora"));
            if let Some((rank, alpha)) = self.lora {
                adapter.insert("rank".into(), json!(rank));
                adapter.insert("alpha".into(), json!(alpha));
            }
            if let Some(proj) = self.train_multimodal_projector {
                adapter.insert("train_multimodal_projector".into(), json!(proj));
            }
            body.insert("adapter".into(), Value::Object(adapter));
        }
        if let Some(v) = self.idle_timeout_s {
            body.insert("idle_timeout_s".into(), json!(v));
        }
        if let Some(v) = self.autosave_every {
            body.insert("autosave_every".into(), json!(v));
        }
        if let Some(v) = self.max_snapshots {
            body.insert("max_snapshots".into(), json!(v));
        }
        if let Some(v) = self.snapshot_ttl_s {
            body.insert("snapshot_ttl_s".into(), json!(v));
        }
        if let Some(v) = self.checkpoint_ttl_s {
            body.insert("checkpoint_ttl_s".into(), json!(v));
        }
        if let Some(v) = self.total_steps {
            body.insert("total_steps".into(), json!(v));
        }
        if let Some(v) = &self.project {
            body.insert("project".into(), json!(v));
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

/// One generated continuation: its tokens and log-probs, optional `top_logprobs`, `text`,
/// `finish_reason` (`stop`, `length` or `context_full`) and the parsed assistant `message`
/// (`parsed` false: a malformed tool call, the raw text in `message.content`).
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub tokens: Vec<i32>,
    pub logprobs: Vec<f32>,
    pub top_logprobs: Option<Vec<Vec<TopLogprob>>>,
    pub text: String,
    pub finish_reason: String,
    pub message: SampledAssistantMessage,
    pub parsed: bool,
}

/// One prompt's tokens (as rendered; train on them), optional `prompt_logprobs`, client-attached
/// `media`, and its samples. `reset`: a continue whose template rewrote history, so `prompt_tokens`
/// are a fresh render.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleGroup {
    pub prompt_tokens: Vec<i32>,
    pub prompt_logprobs: Option<Vec<f32>>,
    pub media: Vec<MediaItem>,
    pub reset: bool,
    pub samples: Vec<Sample>,
}

/// A `snapshot` op's result: the snapshot's seq and the optimizer step it froze.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnapshotOutput {
    pub seq: i64,
    pub step: i64,
}

impl OpOutput for SnapshotOutput {
    fn decode(v: Value) -> Result<Self> {
        let r: SnapshotResult = from_value(v)?;
        Ok(SnapshotOutput {
            seq: r.snapshot.seq,
            step: r.snapshot.step,
        })
    }
}

/// Exactly what a chat datum trains.
#[derive(Debug, Clone, PartialEq)]
pub struct Rendered {
    pub tokens: Vec<i32>,
    pub weights: Vec<f32>,
    pub truncated: bool,
    pub media: Vec<MediaItem>,
}

/// What an [`OpFuture`] resolves to: decoded from the op's result JSON.
pub trait OpOutput: Sized {
    fn decode(v: Value) -> Result<Self>;

    fn decode_with_media(v: Value, _media: Option<Vec<Vec<MediaItem>>>) -> Result<Self> {
        Self::decode(v)
    }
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
        Self::decode_with_media(v, None)
    }

    fn decode_with_media(v: Value, media: Option<Vec<Vec<MediaItem>>>) -> Result<Self> {
        let r: SampleResult = from_value(v)?;
        let mut media_list = media.unwrap_or_default();
        r.results
            .iter()
            .enumerate()
            .map(|(idx, g)| {
                let item_media = if idx < media_list.len() {
                    std::mem::take(&mut media_list[idx])
                } else {
                    Vec::new()
                };
                Ok(SampleGroup {
                    prompt_tokens: decode_int32(&g.prompt_tokens)?,
                    prompt_logprobs: g.prompt_logprobs.as_ref().map(decode_float32).transpose()?,
                    media: item_media,
                    reset: g.reset,
                    samples: g
                        .samples
                        .iter()
                        .map(|s| {
                            Ok(Sample {
                                tokens: decode_int32(&s.tokens)?,
                                logprobs: decode_float32(&s.logprobs)?,
                                top_logprobs: s.top_logprobs.clone(),
                                text: s.text.clone(),
                                finish_reason: s.finish_reason.as_str().to_string(),
                                message: s.message.clone(),
                                parsed: s.parsed,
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
                    media: d.media.clone().unwrap_or_default(),
                })
            })
            .collect()
    }
}

// ---------------------------------------------------------------- session

const LONG_POLL_S: u32 = 30;
/// The ops/wait long-poll while snapshot samples are outstanding: short, because it covers only
/// the ops known when it starts. One ops/wait takes at most `WAIT_IDS_MAX` ids.
const LANE_POLL_S: f64 = 2.0;
const WAIT_IDS_MAX: usize = 1024;
/// A snapshot sample's default server deadline.
const SAMPLE_DEADLINE_S: u32 = 900;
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
    /// Client-side media extracted from seq-lane `sample` prompts, keyed by seq.
    sample_media: HashMap<i64, Vec<Vec<MediaItem>>>,
    /// Snapshot samples (no seq) by op id: sent and not known finished, and finished not read.
    lane: HashSet<String>,
    lane_finished: HashMap<String, TrainerOp>,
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

    /// The op's id once known from the server.
    pub fn op_id(&self) -> Option<String> {
        let ops = self.session.ops.lock().unwrap();
        if let Some(op) = ops.finished.get(&self.seq) {
            return Some(op.id.clone());
        }
        ops.outstanding.get(&self.seq).and_then(|id| id.clone())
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
        self.forward_backward_with(data, loss, OpOptions::default())
            .await
    }

    /// [`forward_backward`](Self::forward_backward) with a `temperature`.
    pub async fn forward_backward_with(
        &self,
        data: &[Datum],
        loss: Loss,
        o: OpOptions,
    ) -> Result<OpFuture<'_, ForwardBackwardResult>> {
        let mut body = json!({ "data": wire_data(data)?, "loss": loss.wire() });
        if let Some(t) = o.temperature.or(loss.is_rl().then_some(1.0)) {
            body["temperature"] = json!(t);
        }
        self.submit("forward_backward", body).await
    }

    /// Per-token log-probs under `weights` (`current`, `base`, `initial` or a live snapshot,
    /// `snapshot:<seq>`: [`Snapshot::weights`]); nothing is trained.
    pub async fn forward(
        &self,
        data: &[Datum],
        weights: &str,
    ) -> Result<OpFuture<'_, ForwardOutput>> {
        self.forward_with(data, weights, OpOptions::default()).await
    }

    /// [`forward`](Self::forward) with a `temperature`.
    pub async fn forward_with(
        &self,
        data: &[Datum],
        weights: &str,
        o: OpOptions,
    ) -> Result<OpFuture<'_, ForwardOutput>> {
        let mut body = json!({ "data": wire_data(data)?, "weights": weights });
        if let Some(t) = o.temperature {
            body["temperature"] = json!(t);
        }
        self.submit("forward", body).await
    }

    /// Freezes the adapter as it is after the ops sent so far: a [`Snapshot`] to sample from
    /// while training goes on (its samples queue until it is applied). Release it when done; a
    /// trainer holds `max_snapshots` (4) at most, and the server releases one unused for
    /// `snapshot_ttl_s`.
    pub async fn snapshot(&self) -> Result<Snapshot<'_>> {
        let op: OpFuture<'_, SnapshotOutput> = self.submit("snapshot", json!({})).await?;
        Ok(Snapshot {
            session: self,
            seq: op.seq,
            step: Mutex::new(None),
            released: AtomicBool::new(false),
        })
    }

    /// The trainer's pending and live snapshots.
    pub async fn snapshots(&self) -> Result<Vec<SnapshotInfo>> {
        let page: Page<SnapshotInfo> = self.c.t().json(Req::get(self.path("snapshots"))).await?;
        Ok(page.data)
    }

    /// Mints a scoped server-side OpenAI + Anthropic sampling endpoint bound to this trainer (or snapshot).
    pub async fn endpoint(&self, o: &EndpointOptions) -> Result<TrainerEndpoint> {
        let mut body = Map::new();
        if let Some(seq) = o.snapshot_seq {
            body.insert("snapshot_seq".into(), json!(seq));
        }
        if let Some(ttl_s) = o.ttl_s {
            body.insert("ttl_s".into(), json!(ttl_s));
        }
        if let Some(thinking) = &o.thinking {
            body.insert("thinking".into(), json!(thinking));
        }
        if let Some(preserve) = o.preserve_thinking {
            body.insert("preserve_thinking".into(), json!(preserve));
        }
        if let Some(effort) = &o.reasoning_effort {
            body.insert("reasoning_effort".into(), json!(effort));
        }
        let mut ep: TrainerEndpoint = self
            .c
            .t()
            .json(Req::post(self.path("endpoint-tokens")).json(Value::Object(body)))
            .await?;
        ep.openai_base_url = resolve_endpoint_url(self.c.base_url(), ep.openai_base_url);
        ep.anthropic_base_url = resolve_endpoint_url(self.c.base_url(), ep.anthropic_base_url);
        Ok(ep)
    }

    /// Fetches recorded token-aligned trajectories captured on this trainer's server-side endpoint.
    pub async fn trajectories(
        &self,
        session_id: Option<&str>,
    ) -> Result<Vec<DecodedSessionTrajectory>> {
        let path = match session_id {
            Some(sid) => self.path(&format!("sessions/{}/trajectories", seg(sid))),
            None => self.path("sessions"),
        };
        let resp: WireSessionsResponse = self.c.t().json(Req::get(path)).await?;
        resp.data.into_iter().map(decode_session_trajectory).collect()
    }

    /// Clears recorded endpoint session trajectories (all sessions, or one `session_id`).
    pub async fn clear_sessions(&self, session_id: Option<&str>) -> Result<i64> {
        let path = match session_id {
            Some(sid) => self.path(&format!("sessions/{}", seg(sid))),
            None => self.path("sessions"),
        };
        let resp: WireClearSessionsResponse =
            self.c.t().json(Req::new(Method::DELETE, path)).await?;
        Ok(resp.cleared)
    }

    /// One AdamW step on the pending gradients.
    pub async fn optim_step(&self, o: AdamW) -> Result<OpFuture<'_, OptimStepResult>> {
        if o.auto_lr && o.lr > 0.0 {
            return Err(Error::InvalidInput(
                "AdamW cannot set both auto_lr=true and a positive lr".into(),
            ));
        }
        let mut m = Map::new();
        m.insert(
            "lr".into(),
            if o.auto_lr {
                json!("auto")
            } else {
                json!(o.lr)
            },
        );
        if let Some(obj) = o.objective {
            m.insert("objective".into(), json!(obj));
        }
        m.insert("beta1".into(), json!(o.beta1));
        m.insert("beta2".into(), json!(o.beta2));
        m.insert("eps".into(), json!(o.eps));
        m.insert("weight_decay".into(), json!(o.weight_decay));
        m.insert("grad_clip_norm".into(), json!(o.grad_clip_norm));
        self.submit("optim_step", Value::Object(m)).await
    }

    /// Samples from the current weights, in op order (train one with [`Datum::from_sample`] or [`Datum::from_sample_group`]).
    pub async fn sample(
        &self,
        prompts: &[Prompt],
        o: &SampleOptions,
    ) -> Result<OpFuture<'_, Vec<SampleGroup>>> {
        let media = prompt_media_list(prompts);
        let fut = self.submit("sample", sample_body(prompts, o)).await?;
        if media.iter().any(|m| !m.is_empty()) {
            self.ops.lock().unwrap().sample_media.insert(fut.seq, media);
        }
        Ok(fut)
    }

    /// Streams token-by-token deltas for a sample op (SSE) while exposing [`SampleStream::result`].
    pub async fn sample_stream(
        &self,
        prompts: &[Prompt],
        o: &SampleOptions,
    ) -> Result<SampleStream<'_>> {
        let mut opts = o.clone();
        opts.stream = true;
        let fut = self.sample(prompts, &opts).await?;
        let op_id = fut.op_id().ok_or_else(|| {
            Error::InvalidInput("sample op did not return an id for streaming".into())
        })?;
        Ok(SampleStream::from_seq(self, op_id, fut))
    }

    /// Saves the full state (weights, AdamW state, pending gradients, step) as a checkpoint
    /// to [`Trainers::resume`] from.
    pub async fn save_state(&self, name: Option<&str>) -> Result<OpFuture<'_, SaveStateResult>> {
        self.submit("save_state", named(name)).await
    }

    /// Saves the full state with optional `name`, `ttl_s`, and `metadata`.
    pub async fn save_state_with(
        &self,
        o: &SaveStateOptions,
    ) -> Result<OpFuture<'_, SaveStateResult>> {
        let mut body = Map::new();
        if let Some(name) = &o.name {
            body.insert("name".into(), json!(name));
        }
        if let Some(ttl_s) = o.ttl_s {
            body.insert("ttl_s".into(), json!(ttl_s));
        }
        if let Some(metadata) = &o.metadata {
            body.insert("metadata".into(), Value::Object(metadata.clone()));
        }
        self.submit("save_state", Value::Object(body)).await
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
    /// or `failed`). `abort` fails the ops the worker has not taken yet instead and returns at once (the ones it took finish). Idempotent;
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

    /// POSTs a snapshot sample (no seq; a resend after a lost answer carries the same request
    /// key, so it returns the op it created).
    async fn submit_lane(
        &self,
        snapshot: i64,
        body: Value,
        media: Vec<Vec<MediaItem>>,
    ) -> Result<SampleFuture<'_>> {
        let req =
            || Req::post(self.path(&format!("snapshots/{snapshot}/sample"))).json(body.clone());
        let op: TrainerOp = match self.c.t().json(req()).await {
            Ok(op) => op,
            Err(e) if matches!(e.status(), 400..=499) && !matches!(e.status(), 408 | 429) => {
                return Err(e)
            }
            Err(e @ Error::InvalidInput(_)) => return Err(e),
            Err(_) => self.c.t().json(req()).await?,
        };
        let id = op.id.clone();
        let mut ops = self.ops.lock().unwrap();
        if matches!(op.status, TrainerOpStatus::Done | TrainerOpStatus::Failed) {
            ops.lane_finished.insert(id.clone(), op);
        } else {
            ops.lane.insert(id.clone());
        }
        Ok(SampleFuture {
            session: self,
            id,
            media,
        })
    }

    /// Waits until the snapshot sample `id` is finished.
    async fn wait_lane(&self, id: &str) -> Result<TrainerOp> {
        let mut failures = 0u32;
        let mut backoff = Duration::from_millis(500);
        loop {
            if let Some(op) = self.ops.lock().unwrap().lane_finished.remove(id) {
                return Ok(op);
            }
            let _turn = self.poll.lock().await;
            {
                let ops = self.ops.lock().unwrap();
                if ops.lane_finished.contains_key(id) {
                    continue;
                }
                if !ops.lane.contains(id) {
                    return Err(Error::InvalidInput(format!(
                        "snapshot sample {id} was already read"
                    )));
                }
            }
            match self.wait_ops().await {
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

    /// One ops/wait over every outstanding op of both lanes: it answers as soon as one finished.
    async fn wait_ops(&self) -> Result<()> {
        let ids: Vec<String> = {
            let ops = self.ops.lock().unwrap();
            ops.outstanding
                .values()
                .flatten()
                .cloned()
                .chain(ops.lane.iter().cloned())
                .take(WAIT_IDS_MAX)
                .collect()
        };
        if ids.is_empty() {
            return Ok(());
        }
        #[derive(serde::Deserialize)]
        struct Waited {
            data: Vec<TrainerOp>,
        }
        let page: Waited = self
            .c
            .t()
            .json(
                Req::post(self.path("ops/wait")).json(json!({ "ids": ids, "wait_s": LANE_POLL_S })),
            )
            .await?;
        let mut ops = self.ops.lock().unwrap();
        for op in page.data {
            if !matches!(op.status, TrainerOpStatus::Done | TrainerOpStatus::Failed) {
                continue;
            }
            match op.seq {
                None => {
                    if ops.lane.remove(&op.id) {
                        ops.lane_finished.insert(op.id.clone(), op);
                    }
                }
                Some(seq) => {
                    if ops.outstanding.remove(&seq).is_some() {
                        ops.finished.insert(seq, op);
                    }
                }
            }
        }
        Ok(())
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
            let lane_work = !self.ops.lock().unwrap().lane.is_empty();
            let polled = match target_id {
                _ if lane_work => self.wait_ops().await,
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
        let media = op
            .seq
            .and_then(|seq| self.ops.lock().unwrap().sample_media.remove(&seq));
        self.output_with_media(op, media).await
    }

    async fn output_with_media<T: OpOutput>(
        &self,
        op: TrainerOp,
        media: Option<Vec<Vec<MediaItem>>>,
    ) -> Result<T> {
        if op.status == TrainerOpStatus::Failed || op.error.is_some() {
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
        T::decode_with_media(raw, media)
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

fn sample_body(prompts: &[Prompt], o: &SampleOptions) -> Value {
    let mut body = json!({
        "prompts": prompts.iter().map(Prompt::wire).collect::<Vec<_>>(),
        "num_samples": o.num_samples, "max_tokens": o.max_tokens, "temperature": o.temperature, "top_p": o.top_p,
    });
    if let Some(top_k) = o.top_k {
        body["top_k"] = json!(top_k);
    }
    if let Some(top_logprobs) = o.top_logprobs.filter(|&k| k > 0) {
        body["top_logprobs"] = json!(top_logprobs);
    }
    if o.prompt_logprobs {
        body["prompt_logprobs"] = json!(true);
    }
    if let Some(stop) = &o.stop {
        body["stop"] = json!(stop);
    }
    if let Some(seed) = o.seed {
        body["seed"] = json!(seed);
    }
    if let Some(weights) = &o.weights {
        body["weights"] = json!(weights);
    }
    if o.stream {
        body["stream"] = json!(true);
    }
    body
}

enum SampleStreamFuture<'s> {
    Seq(OpFuture<'s, Vec<SampleGroup>>),
    Lane(SampleFuture<'s>),
}

/// Streams token-by-token [`SampleDelta`] frames from `GET /v1/trainers/{id}/ops/{op_id}/stream`
/// while holding the op future so [`result`](Self::result) returns the exact final [`SampleGroup`]s.
pub struct SampleStream<'s> {
    session: &'s TrainerSession<'s>,
    op_id: String,
    future: SampleStreamFuture<'s>,
    resp: Option<reqwest::Response>,
    parser: SseParser,
    pending: VecDeque<SampleDelta>,
    last_seq: i64,
    last_stream_id: Option<(u64, u64)>,
    last_event_id: Option<String>,
    finished: bool,
}

impl<'s> SampleStream<'s> {
    fn from_seq(
        session: &'s TrainerSession<'s>,
        op_id: String,
        fut: OpFuture<'s, Vec<SampleGroup>>,
    ) -> Self {
        Self {
            session,
            op_id,
            future: SampleStreamFuture::Seq(fut),
            resp: None,
            parser: SseParser::new(),
            pending: VecDeque::new(),
            last_seq: 0,
            last_stream_id: None,
            last_event_id: None,
            finished: false,
        }
    }

    fn from_lane(session: &'s TrainerSession<'s>, op_id: String, fut: SampleFuture<'s>) -> Self {
        Self {
            session,
            op_id,
            future: SampleStreamFuture::Lane(fut),
            resp: None,
            parser: SseParser::new(),
            pending: VecDeque::new(),
            last_seq: 0,
            last_stream_id: None,
            last_event_id: None,
            finished: false,
        }
    }

    /// The op's id.
    pub fn op_id(&self) -> &str {
        &self.op_id
    }

    async fn ensure_connected(&mut self) -> Result<()> {
        if self.resp.is_some() {
            return Ok(());
        }
        let mut req = Req::new(
            Method::GET,
            self.session
                .path(&format!("ops/{}/stream", seg(&self.op_id))),
        );
        req.accept = Some("text/event-stream");
        req.deadline = Deadline::Streaming;
        let resp = self.session.c.t().send(&req).await?;
        self.resp = Some(resp);
        Ok(())
    }

    /// Returns the next incremental [`SampleDelta`], or `None` once the stream ends (`done`/`error`/EOF).
    pub async fn next_delta(&mut self) -> Result<Option<SampleDelta>> {
        loop {
            if let Some(d) = self.pending.pop_front() {
                return Ok(Some(d));
            }
            if self.finished {
                return Ok(None);
            }
            self.ensure_connected().await?;
            let chunk =
                self.resp
                    .as_mut()
                    .unwrap()
                    .chunk()
                    .await
                    .map_err(|e| Error::Connection {
                        method: "GET".into(),
                        url: self
                            .session
                            .path(&format!("ops/{}/stream", seg(&self.op_id))),
                        cause: e.to_string(),
                    })?;
            let Some(bytes) = chunk else {
                self.finished = true;
                return Ok(None);
            };
            for ev in self.parser.feed(&bytes) {
                if ev.data.is_empty() {
                    continue;
                }
                let kind = if ev.event.is_empty() || ev.event == "message" {
                    "delta"
                } else {
                    ev.event.as_str()
                };
                if kind == "done" || kind == "error" {
                    self.finished = true;
                    break;
                }
                if kind != "delta" {
                    continue;
                }
                let v: Value = serde_json::from_str(&ev.data).map_err(|e| Error::Decode {
                    method: "GET".into(),
                    url: self
                        .session
                        .path(&format!("ops/{}/stream", seg(&self.op_id))),
                    message: format!("malformed sample delta: {e}"),
                })?;
                let mut seq = self.last_seq + 1;
                if let Some(raw_id) = ev.id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    if let Some((left, right)) = raw_id.split_once('-') {
                        if let (Ok(ms), Ok(sub)) = (left.parse::<u64>(), right.parse::<u64>()) {
                            if self.last_stream_id.is_some_and(|prev| (ms, sub) <= prev) {
                                continue;
                            }
                            self.last_stream_id = Some((ms, sub));
                            self.last_event_id = Some(raw_id.to_string());
                        } else {
                            if self.last_event_id.as_deref() == Some(raw_id) {
                                continue;
                            }
                            self.last_event_id = Some(raw_id.to_string());
                        }
                    } else if let Ok(parsed) = raw_id.parse::<i64>() {
                        if parsed <= self.last_seq {
                            continue;
                        }
                        seq = parsed;
                        self.last_event_id = Some(raw_id.to_string());
                    } else {
                        if self.last_event_id.as_deref() == Some(raw_id) {
                            continue;
                        }
                        self.last_event_id = Some(raw_id.to_string());
                    }
                }
                self.last_seq = seq;
                let tokens = v
                    .get("delta_tokens")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_i64().map(|n| n as i32))
                            .collect()
                    })
                    .unwrap_or_default();
                let logprobs = v
                    .get("delta_logprobs")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_f64().map(|n| n as f32))
                            .collect()
                    })
                    .unwrap_or_default();
                self.pending.push_back(SampleDelta {
                    index: v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize,
                    tokens,
                    text: v
                        .get("delta_text")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    logprobs,
                    done: v.get("done").and_then(Value::as_bool).unwrap_or(false),
                    seq,
                });
            }
        }
    }

    /// Waits for and returns the exact final [`SampleGroup`]s for this stream.
    pub async fn result(self) -> Result<Vec<SampleGroup>> {
        match self.future {
            SampleStreamFuture::Seq(fut) => fut.result().await,
            SampleStreamFuture::Lane(fut) => fut.result().await,
        }
    }
}

/// Frozen weights of a trainer ([`TrainerSession::snapshot`]): an exact copy of the adapter
/// after the ops before it. [`sample`](Self::sample) runs on the trainer's sample lane (no seq;
/// batched with other rollouts' turns, between training ops); multi-turn rollouts send
/// [`Prompt::Continue`]. [`release`](Self::release) it when done.
pub struct Snapshot<'s> {
    session: &'s TrainerSession<'s>,
    /// The snapshot op's seq: its id in the trainer.
    pub seq: i64,
    step: Mutex<Option<i64>>,
    released: AtomicBool,
}

impl<'s> Snapshot<'s> {
    /// The snapshot as `forward` weights (`snapshot:<seq>`).
    pub fn weights(&self) -> String {
        format!("snapshot:{}", self.seq)
    }

    /// The optimizer step it froze (waits until the snapshot is applied).
    pub async fn step(&self) -> Result<i64> {
        if let Some(step) = *self.step.lock().unwrap() {
            return Ok(step);
        }
        let op = self.session.wait(self.seq).await?;
        let out: SnapshotOutput = self.session.output(op).await?;
        *self.step.lock().unwrap() = Some(out.step);
        Ok(out.step)
    }

    /// Samples from the snapshot.
    pub async fn sample(
        &self,
        prompts: &[Prompt],
        o: &SnapshotSampleOptions,
    ) -> Result<SampleFuture<'s>> {
        if self.released.load(Ordering::Relaxed) {
            return Err(Error::InvalidInput("this snapshot was released".into()));
        }
        let media = prompt_media_list(prompts);
        let mut body = sample_body(prompts, &o.sample);
        body["request_key"] = json!(o.request_key.clone().unwrap_or_else(|| random_hex(16)));
        body["deadline_s"] = json!(o.deadline_s.unwrap_or(SAMPLE_DEADLINE_S));
        self.session.submit_lane(self.seq, body, media).await
    }

    /// Streams token-by-token deltas from this snapshot (SSE).
    pub async fn sample_stream(
        &self,
        prompts: &[Prompt],
        o: &SnapshotSampleOptions,
    ) -> Result<SampleStream<'s>> {
        let mut opts = o.clone();
        opts.sample.stream = true;
        let fut = self.sample(prompts, &opts).await?;
        let op_id = fut.id().to_string();
        Ok(SampleStream::from_lane(self.session, op_id, fut))
    }

    /// Mints a scoped server-side OpenAI + Anthropic sampling endpoint bound to this snapshot.
    pub async fn endpoint(&self, o: &EndpointOptions) -> Result<TrainerEndpoint> {
        let mut opts = o.clone();
        opts.snapshot_seq = Some(self.seq);
        self.session.endpoint(&opts).await
    }

    /// Fetches recorded token-aligned trajectories for this snapshot's trainer.
    pub async fn trajectories(
        &self,
        session_id: Option<&str>,
    ) -> Result<Vec<DecodedSessionTrajectory>> {
        self.session.trajectories(session_id).await
    }

    /// Clears recorded endpoint session trajectories on this snapshot's trainer.
    pub async fn clear_sessions(&self, session_id: Option<&str>) -> Result<i64> {
        self.session.clear_sessions(session_id).await
    }

    /// Releases it (idempotent): its queued samples fail `snapshot_released`.
    pub async fn release(&self) -> Result<Option<SnapshotInfo>> {
        if self.released.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let out: SnapshotInfo = self
            .session
            .c
            .t()
            .json(Req::new(
                Method::DELETE,
                self.session.path(&format!("snapshots/{}", self.seq)),
            ))
            .await?;
        self.released.store(true, Ordering::Relaxed);
        Ok(Some(out))
    }
}

/// A queued snapshot sample: [`result`](Self::result) waits for it through `ops/wait`.
pub struct SampleFuture<'s> {
    session: &'s TrainerSession<'s>,
    id: String,
    media: Vec<Vec<MediaItem>>,
}

impl SampleFuture<'_> {
    /// The op's id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Waits for the sample and decodes it.
    pub async fn result(self) -> Result<Vec<SampleGroup>> {
        let op = self.session.wait_lane(&self.id).await?;
        let media = if self.media.iter().any(|m| !m.is_empty()) {
            Some(self.media)
        } else {
            None
        };
        self.session.output_with_media(op, media).await
    }
}

fn named(name: Option<&str>) -> Value {
    match name {
        Some(n) => json!({ "name": n }),
        None => json!({}),
    }
}

/// Decoupled sample-only client wrapping a `mode: "sample"` [`TrainerSession`].
///
/// Allocates no optimizer or gradient buffers and exposes only sampling, forward log-probs,
/// chat rendering, snapshots, and `close`.
pub struct SamplingClient<'c> {
    session: TrainerSession<'c>,
}

impl<'c> SamplingClient<'c> {
    /// The underlying sample-only trainer metadata.
    pub fn trainer(&self) -> &Trainer {
        self.session.trainer()
    }

    /// Borrow the underlying [`TrainerSession`].
    pub fn session(&self) -> &TrainerSession<'c> {
        &self.session
    }

    /// Re-reads the sample-only trainer (status, usage, ...).
    pub async fn refresh(&mut self) -> Result<&Trainer> {
        self.session.refresh().await
    }

    /// Samples completions from the loaded weights.
    pub async fn sample(
        &self,
        prompts: &[Prompt],
        o: &SampleOptions,
    ) -> Result<OpFuture<'_, Vec<SampleGroup>>> {
        self.session.sample(prompts, o).await
    }

    /// Streams token-by-token deltas from the loaded (or hot-swapped) weights.
    pub async fn sample_stream(
        &self,
        prompts: &[Prompt],
        o: &SampleOptions,
    ) -> Result<SampleStream<'_>> {
        self.session.sample_stream(prompts, o).await
    }

    /// Per-token log-probs under `weights` (`current`, `base`, `initial`, or `snapshot:<seq>`).
    pub async fn forward(
        &self,
        data: &[Datum],
        weights: &str,
    ) -> Result<OpFuture<'_, ForwardOutput>> {
        self.session.forward(data, weights).await
    }

    /// [`forward`](Self::forward) with an explicit `temperature`.
    pub async fn forward_with(
        &self,
        data: &[Datum],
        weights: &str,
        o: OpOptions,
    ) -> Result<OpFuture<'_, ForwardOutput>> {
        self.session.forward_with(data, weights, o).await
    }

    /// Renders chats with the model's pinned chat template.
    pub async fn render(&self, chats: &[Datum]) -> Result<OpFuture<'_, Vec<Rendered>>> {
        self.session.render(chats).await
    }

    /// Freezes a snapshot for concurrent sample-lane rollouts.
    pub async fn snapshot(&self) -> Result<Snapshot<'_>> {
        self.session.snapshot().await
    }

    /// Lists pending and live snapshots.
    pub async fn snapshots(&self) -> Result<Vec<SnapshotInfo>> {
        self.session.snapshots().await
    }

    /// Mints a scoped server-side OpenAI + Anthropic sampling endpoint for this sampler.
    pub async fn endpoint(&self, o: &EndpointOptions) -> Result<TrainerEndpoint> {
        self.session.endpoint(o).await
    }

    /// Fetches recorded token-aligned trajectories captured on this sampler's endpoint.
    pub async fn trajectories(
        &self,
        session_id: Option<&str>,
    ) -> Result<Vec<DecodedSessionTrajectory>> {
        self.session.trajectories(session_id).await
    }

    /// Clears recorded endpoint session trajectories on this sampler.
    pub async fn clear_sessions(&self, session_id: Option<&str>) -> Result<i64> {
        self.session.clear_sessions(session_id).await
    }

    /// Closes the sample-only trainer and releases its GPU.
    pub async fn close(&mut self, abort: bool) -> Result<&Trainer> {
        self.session.close(abort).await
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
        if o.lora.is_some() || o.train_multimodal_projector.is_some() {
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

    /// Opens a decoupled sample-only client (`mode: "sample"`) on `model` (a catalog LLM or artifact).
    pub async fn open_sampler(
        &self,
        model: &str,
        o: &TrainerOptions,
    ) -> Result<SamplingClient<'c>> {
        let mut opts = o.clone();
        opts.mode = Some(TrainerMode::Sample);
        Ok(SamplingClient {
            session: self.create(model, &opts).await?,
        })
    }

    /// Opens a decoupled sample-only client (`mode: "sample"`) from a saved checkpoint.
    pub async fn open_sampler_from_checkpoint(
        &self,
        checkpoint: &str,
        o: &TrainerOptions,
    ) -> Result<SamplingClient<'c>> {
        let mut opts = o.clone();
        opts.mode = Some(TrainerMode::Sample);
        Ok(SamplingClient {
            session: self.resume(checkpoint, &opts).await?,
        })
    }

    /// Drives an existing trainer (another process's, or one from `list`).
    pub async fn session(&self, id: &str) -> Result<TrainerSession<'c>> {
        Ok(TrainerSession::new(self.c, self.get(id).await?))
    }
}
