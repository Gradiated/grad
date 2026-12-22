use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
#[derive(Default)]
pub(super) struct History {
    pub rows: Vec<Value>,
    head: Option<usize>,
    continuing: bool,
}

fn bytes(tensor: &Value) -> Result<Vec<u8>> {
    let raw = tensor["b64"].as_str().ok_or_else(Problem::internal)?;
    STANDARD
        .decode(raw)
        .ok()
        .filter(|v| v.len() % 4 == 0)
        .ok_or_else(Problem::internal)
}

pub(super) fn count(tensor: &Value) -> Result<usize> {
    Ok(bytes(tensor)?.len() / 4)
}

fn matches_inkling_replay((stored, sent): (&Value, &Value)) -> bool {
    if stored == sent {
        return true;
    }
    if stored["role"] != "assistant" || sent["role"] != "assistant" {
        return false;
    }
    // Clients can omit the display name and the empty channel used to
    // disambiguate literal </think> text. Never infer nonempty reasoning.
    let mut replay = sent.clone();
    if replay.get("name").is_none() && stored["name"].is_string() {
        replay["name"] = stored["name"].clone();
    }
    if replay["reasoning_content"].is_null() && stored["reasoning_content"] == "" {
        replay["reasoning_content"] = json!("");
    }
    if replay == *stored {
        return true;
    }
    // Older rows can predate the empty literal-answer marker.
    let mut prior = stored.clone();
    protocol::normalize_inkling_literal(&mut prior);
    replay == prior
}

impl History {
    pub fn from_rows(rows: Vec<Value>) -> Self {
        Self {
            rows,
            ..Default::default()
        }
    }
    pub fn prepare(&mut self, turn: &mut Turn, explicit: bool) -> Value {
        // Prefer the longest matching history, then an exact match at that
        // length. Never infer an omitted name from equally plausible choices.
        let mut matched = None;
        let mut best = (0, false);
        let mut ambiguous = false;
        for (i, row) in self.rows.iter().enumerate() {
            let Some(prior) = row["messages"].as_array() else {
                continue;
            };
            if row["tools"] != turn.tools
                || prior.len() >= turn.messages.len()
                || prior.len() < best.0
            {
                continue;
            }
            let exact = turn.messages.starts_with(prior);
            if !(exact
                || turn.inkling && prior.iter().zip(&turn.messages).all(matches_inkling_replay))
            {
                continue;
            }
            let rank = (prior.len(), exact);
            if rank > best || (rank == best && exact) {
                matched = Some(i);
                best = rank;
                ambiguous = false;
            } else if rank == best {
                ambiguous = true;
                matched = None;
            }
        }
        if ambiguous {
            // An exact completed prefix is safe even if later choices differ
            // only in metadata the client omitted. Do not copy either name.
            matched = self
                .rows
                .iter()
                .enumerate()
                .filter_map(|(i, row)| {
                    let prior = row["messages"].as_array()?;
                    (row["tools"] == turn.tools
                        && row["finish_reason"] == "done"
                        && prior.len() < best.0
                        && turn.messages.starts_with(prior))
                    .then_some((prior.len(), i))
                })
                .max()
                .map(|(_, i)| i);
        } else if let Some(i) = matched.filter(|_| !best.1) {
            let prior = self.rows[i]["messages"].as_array().unwrap();
            for (sent, stored) in turn.messages.iter_mut().zip(prior) {
                sent.clone_from(stored);
                protocol::normalize_inkling_literal(sent);
            }
        }
        let mut prompt = json!({"messages":turn.messages,"thinking":turn.thinking});
        if let Some(effort) = &turn.reasoning_effort {
            prompt["reasoning_effort"] = json!(effort);
        }
        if !turn.tools.is_null() {
            prompt["tools"] = turn.tools.clone();
        }
        self.continuing = false;
        if let Some(row) = matched
            .map(|i| &self.rows[i])
            .filter(|r| r["finish_reason"] == "done")
            .filter(|_| {
                turn.messages
                    .last()
                    .is_some_and(|m| matches!(m["role"].as_str(), Some("user" | "tool")))
            })
        {
            if let Some(segment) = row["segments"].as_array().and_then(|a| a.last()) {
                prompt["tokens"] = segment["tokens"].clone();
                prompt["preserve_thinking"] = turn.preserve.into();
                prompt = json!({"continue":prompt});
                self.continuing = true;
            }
        }
        // An ambiguous replay borrows the exact prefix only for continuation.
        // A fresh prompt must record a new rollout instead of replacing it.
        self.head = if ambiguous {
            matched.filter(|_| self.continuing)
        } else {
            matched.or((explicit && !self.rows.is_empty()).then_some(0))
        };
        let mut request = turn.request.clone();
        request["prompts"] = json!([prompt]);
        request
    }

    pub fn record(&mut self, turn: &Turn, op: &Value, group: &Value) -> Result<()> {
        let prompt = bytes(&group["prompt_tokens"])?;
        let mut new = Vec::new();
        let samples = group["samples"].as_array().ok_or_else(Problem::internal)?;
        for (index, sample) in samples.iter().enumerate() {
            let tokens = bytes(&sample["tokens"])?;
            let logs = bytes(&sample["logprobs"])?;
            if tokens.len() != logs.len() {
                return Err(Problem::internal());
            }
            let mut row=self.head.map(|i|self.rows[i].clone()).unwrap_or_else(||json!({
                "session_id":turn.name,"turns":0,"usage":{"prompt_tokens":0,"completion_tokens":0,"cost_usd":0.0},
                "tools":turn.tools,"segments":[],"metrics":{},"sampling":turn.request
            }));
            if index > 0 || self.head.is_none() {
                row["rollout_id"] = format!("ep_{}", Uuid::new_v4().simple()).into();
            }
            let step = row["turns"].as_i64().unwrap_or_default() as i32;
            let mut messages = turn.messages.clone();
            messages.push(
                turn.answers
                    .get(index)
                    .ok_or_else(Problem::internal)?
                    .clone(),
            );
            row["messages"] = Value::Array(messages);
            row["turns"] = (step + 1).into();
            row["finish_reason"] = if sample["finish_reason"] == "stop"
                // Only the tokenizer can distinguish an actual native turn end
                // from a matched stop string or a generic end-of-text token.
                && (!turn.inkling || (sample["parsed"] == true && sample["native_turn_end"] == true))
            {
                "done".into()
            } else {
                sample["finish_reason"].clone()
            };
            row["policy"] = turn.policy.clone();
            for (field, size) in [
                ("prompt_tokens", prompt.len()),
                ("completion_tokens", tokens.len()),
            ] {
                row["usage"][field] =
                    (row["usage"][field].as_u64().unwrap_or_default() + (size / 4) as u64).into();
            }
            row["usage"]["cost_usd"] = (row["usage"]["cost_usd"].as_f64().unwrap_or_default()
                + op["usage"]["cost_usd"].as_f64().unwrap_or_default() / samples.len() as f64)
                .into();
            let last = row["segments"].as_array().and_then(|a| a.last());
            let prior = if self.continuing && group["reset"] != true {
                last.filter(|seg| bytes(&seg["tokens"]).is_ok_and(|v| prompt.starts_with(&v)))
                    .cloned()
            } else {
                None
            };
            let mut weights = Vec::new();
            let mut probabilities = Vec::new();
            let mut turns = Vec::new();
            if let Some(seg) = prior {
                weights = bytes(&seg["weights"])?;
                probabilities = bytes(&seg["sampling_logprobs"])?;
                turns = bytes(&seg["turn_ids"])?;
                row["segments"].as_array_mut().unwrap().pop();
            } else if last.is_some() {
                let key = if self.continuing {
                    "template_resets"
                } else {
                    "compactions"
                };
                row["metrics"][key] = (row["metrics"][key].as_u64().unwrap_or_default() + 1).into();
            }
            weights.resize(prompt.len(), 0);
            probabilities.resize(prompt.len(), 0);
            turns.resize(prompt.len(), 255);
            probabilities.extend(logs);
            for _ in 0..tokens.len() / 4 {
                weights.extend(1f32.to_le_bytes());
                turns.extend(step.to_le_bytes());
            }
            let mut all = prompt.clone();
            all.extend(tokens);
            let pack =
                |dtype: &str, data: Vec<u8>| json!({"dtype":dtype,"b64":STANDARD.encode(data)});
            row["segments"].as_array_mut().unwrap().push(json!({
                "tokens":pack("int32",all),"weights":pack("float32",weights),
                "sampling_logprobs":pack("float32",probabilities),"turn_ids":pack("int32",turns)
            }));
            new.push(row);
        }
        if let Some(i) = self.head {
            self.rows.remove(i);
        }
        new.append(&mut self.rows);
        new.truncate(1024);
        self.rows = new;
        Ok(())
    }
}
