use crate::{
    invalid,
    render::{array, text, text_tokens, Renderer, Tokens},
    request::{Recipe, Request},
    Result,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub struct Split {
    pub strategy: String,
    fraction: f64,
    pub seed: i64,
    pub held: Vec<bool>,
    eval: usize,
}

impl Split {
    /// Hash the entire session/group identically to the trainer, including
    /// the non-empty-fold correction for tiny datasets.
    pub fn new(req: &Request, records: &[Value]) -> Self {
        let paired = matches!(req.recipe.kind.as_str(), "dpo" | "reward");
        let strategy = req
            .split
            .as_ref()
            .map(|s| s.strategy.as_deref().unwrap_or("by_session"))
            .unwrap_or(if paired { "by_group" } else { "by_session" });
        let fraction = req.split.as_ref().and_then(|s| s.eval_fraction).unwrap_or(
            if matches!(req.recipe.kind.as_str(), "router" | "decision") {
                0.15
            } else {
                0.1
            },
        );
        let seed = req.split.as_ref().and_then(|s| s.seed).unwrap_or(42);
        let fields: &[_] = match strategy {
            "by_session" => &["session_id", "id"],
            "by_group" => &["group_id", "session_id", "id"],
            _ => &["id"],
        };
        let keys: Vec<_> = if req.recipe.kind == "router" && strategy != "random" {
            crate::router::keys(records, strategy)
        } else {
            records
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    fields
                        .iter()
                        .find_map(|k| r[*k].as_str().filter(|s| !s.is_empty()))
                        .map_or_else(|| format!("row:{i}"), str::to_owned)
                })
                .collect()
        };
        let hashes: Vec<_> = keys
            .iter()
            .map(|k| {
                let digest = Sha256::digest(format!("{seed}:{k}"));
                u32::from_be_bytes(digest[..4].try_into().unwrap())
            })
            .collect();
        let mut held: Vec<_> = hashes
            .iter()
            .map(|&h| h as f64 / 4_294_967_296. < fraction)
            .collect();
        if held.iter().all(|&b| b) {
            for (b, key) in held.iter_mut().zip(&keys) {
                *b = key != &keys[0];
            }
        } else if fraction > 0. && !held.iter().any(|&b| b) {
            let (idx, _) = hashes.iter().enumerate().min_by_key(|(_, h)| *h).unwrap();
            if keys.iter().any(|key| key != &keys[idx]) {
                for (b, key) in held.iter_mut().zip(&keys) {
                    *b = key == &keys[idx];
                }
            }
        }
        let eval = held.iter().filter(|&&b| b).count();
        Self {
            strategy: strategy.to_owned(),
            fraction,
            seed,
            held,
            eval,
        }
    }

    pub fn warn_if_empty(&self, warnings: &mut Vec<String>) {
        if self.eval == 0 {
            warnings.push("The eval split is empty; eval metrics will be unavailable. Add records or raise split.eval_fraction.".to_owned());
        }
    }

    pub fn summary(&self) -> Value {
        json!({"strategy":self.strategy,"eval_fraction":self.fraction,"seed":self.seed,
            "train_records":self.held.len()-self.eval,"eval_records":self.eval})
    }
}

fn messages(value: &Value, role: &str) -> Vec<Value> {
    if let Some(s) = value.as_str() {
        vec![json!({"role":role,"content":s})]
    } else {
        array(value).to_vec()
    }
}

fn expected(value: &Value) -> Vec<Value> {
    match value {
        Value::String(s) if !s.trim().is_empty() => messages(value, "assistant"),
        Value::Number(_) => messages(&json!(value.to_string()), "assistant"),
        Value::Object(v) if !v.is_empty() => {
            if v.contains_key("role") {
                return vec![value.clone()];
            }
            if v.get("content").is_some_and(Value::is_string) {
                return messages(&v["content"], "assistant");
            }
            if let Some(a) = v.get("messages").filter(|a| a.is_array()) {
                return expected(a);
            }
            if v.len() == 1 {
                if let Some(s) = v.values().next().filter(|v| v.is_string()) {
                    return expected(s);
                }
            }
            let mut sorted = value.clone();
            sorted.sort_all_objects();
            messages(&json!(sorted.to_string()), "assistant")
        }
        Value::Array(values) => values.iter().flat_map(expected).collect(),
        _ => Vec::new(),
    }
}

pub(super) fn conversation(r: &Value) -> Vec<Value> {
    let mut result = messages(&r["messages"], "user");
    if result.is_empty() {
        if r["schema"] == "grad.trajectory/1" || !array(&r["input"]["messages"]).is_empty() {
            result.extend_from_slice(array(&r["input"]["messages"]));
            result.extend_from_slice(array(&r["output"]["turns"]));
        } else if let Some(prompt) = r.get("prompt") {
            result = messages(prompt, "user");
            result.extend(messages(&r["completion"], "assistant"));
        }
    }
    if result.iter().all(|m| m["role"] == "assistant") {
        return Vec::new();
    }
    if !result.iter().any(|m| m["role"] == "assistant") {
        let target = expected(&r["expected_output"]);
        if target.iter().any(|m| m["role"] == "assistant") {
            result.extend(target);
        }
    }
    result
}

pub(super) fn reference(r: &Value) -> Option<String> {
    let gold = &r["expected_output"];
    if let Some(v) = gold
        .as_str()
        .or_else(|| gold["content"].as_str())
        .or_else(|| gold["label"].as_str())
    {
        return Some(v.to_owned());
    }
    if !array(&r["input"]["messages"]).is_empty() {
        return array(&r["output"]["turns"])
            .iter()
            .rev()
            .find(|m| m["role"] == "assistant")
            .map(text);
    }
    if r.get("prompt").is_some() {
        return r
            .get("completion")
            .map(|v| messages(v, "assistant").iter().map(text).collect());
    }
    array(&r["messages"])
        .iter()
        .rev()
        .find(|m| m["role"] == "assistant")
        .map(text)
}

pub(super) fn prompt(record: &Value) -> Vec<Value> {
    let mut prompt = conversation(record);
    while prompt.last().is_some_and(|m| m["role"] == "assistant") {
        prompt.pop();
    }
    prompt
}

// Match the teacher labeling task in server/rust/src/evals/plan.rs.
fn labeling_prompt(r: &Value) -> Vec<Value> {
    let input = array(&r["input"]["messages"]);
    if !input.is_empty() {
        return input.to_vec();
    }
    if let Some(raw) = r.get("prompt") {
        return messages(raw, "user");
    }
    let chat = array(&r["messages"]);
    let end = chat
        .iter()
        .rposition(|m| m["role"] == "assistant")
        .unwrap_or(chat.len());
    // Only the messages form is filtered for a user turn by the teacher.
    // Explicit nonempty prompts must pass the student's template validation.
    let prompt = &chat[..end];
    if prompt.iter().any(|m| m["role"] == "user") {
        prompt.to_vec()
    } else {
        Vec::new()
    }
}

fn grpo_prompt(r: &Value) -> Vec<Value> {
    let input = array(&r["input"]["messages"]);
    if !input.is_empty() {
        return input.to_vec();
    }
    if let Some(prompt) = r.get("prompt") {
        return messages(prompt, "user");
    }
    // The trainer samples from everything before the trailing run of assistant turns,
    // including a final tool result (which may carry images).
    let chat = array(&r["messages"]);
    let cut = chat.len()
        - chat
            .iter()
            .rev()
            .take_while(|m| m["role"] == "assistant")
            .count();
    chat[..cut].to_vec()
}

fn has_reference(r: &Value) -> bool {
    let gold = &r["expected_output"];
    if let Some(s) = gold.as_str() {
        return !s.trim().is_empty();
    }
    if gold.is_number() {
        return true;
    }
    if let Some(v) = gold.as_object() {
        for key in ["content", "answer", "label"] {
            if v.get(key)
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
            {
                return true;
            }
        }
        if v.len() == 1
            && v.values()
                .next()
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
        {
            return true;
        }
    }
    reference(r).is_some_and(|s| !s.trim().is_empty())
}

fn has_target(chat: &[Value]) -> bool {
    chat.iter().any(|m| {
        m["role"] == "assistant"
            && (!text(m).trim().is_empty() || !array(&m["tool_calls"]).is_empty())
    })
}

// The trainer renders content parts with str(). String values inside a list
// or dictionary use Python's quoted representation, unlike a bare text part.
fn quoted_text(s: &str) -> String {
    use std::{fmt::Write, sync::LazyLock};
    // Python 3.13 repr uses Unicode 15.1. Escape later assignments even if
    // the regex crate already knows them, along with Other and Separator
    // characters except ASCII space.
    static UNPRINTABLE: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"[\p{C}\p{Z}\P{Age=15.1}]").unwrap());
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\\' => out.push_str("\\\\"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c != ' ' && UNPRINTABLE.is_match(c.encode_utf8(&mut [0; 4])) => {
                let code = c as u32;
                if code < 256 {
                    write!(out, "\\x{code:02x}").unwrap();
                } else if code <= 0xffff {
                    write!(out, "\\u{code:04x}").unwrap();
                } else {
                    write!(out, "\\U{code:08x}").unwrap();
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

// serde_json may have rounded an oversized integer to a float before the
// planner sees it. During comparison only, check whether the other response
// spells that same number as an integer at this exact position in the text.
fn possible_integer(n: f64, remaining: &str) -> Option<&str> {
    if n > i64::MIN as f64 && n < u64::MAX as f64 {
        return None;
    }
    let digits = remaining.strip_prefix('-').unwrap_or(remaining);
    // Bound the lookahead even for long runs of digits. A finite f64 has
    // at most 309 integer digits and an overflowing i64 has at least 19.
    let len = digits
        .bytes()
        .take(310)
        .take_while(u8::is_ascii_digit)
        .count();
    if !(19..=309).contains(&len) {
        return None;
    }
    let token = &remaining[..remaining.len() - digits.len() + len];
    let parsed = serde_json::from_str::<serde_json::Number>(token).ok()?;
    (parsed.is_f64() && parsed.as_f64() == Some(n)).then_some(token)
}

// Source JSON is available during local snapshot creation. A server plan
// may have only parsed values and a candidate spelling on the other side.
#[derive(Clone, Copy)]
enum NumberSpelling<'a> {
    Parsed,
    Candidate(&'a str),
    Source(&'a str),
}

fn write_preference_text(
    value: &Value,
    out: &mut String,
    spelling: NumberSpelling<'_>,
) -> serde_json::Result<()> {
    use serde_json::value::RawValue;
    use NumberSpelling::*;
    match value {
        Value::Bool(true) => out.push_str("True"),
        Value::Bool(false) => out.push_str("False"),
        Value::Null => out.push_str("None"),
        Value::String(s) => out.push_str(&quoted_text(s)),
        Value::Array(values) => {
            let raw = match spelling {
                Source(s) => Some(serde_json::from_str::<Vec<&RawValue>>(s)?),
                _ => None,
            };
            out.push('[');
            for (index, item) in values.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                let child = raw
                    .as_ref()
                    .map_or(spelling, |items| Source(items[index].get()));
                write_preference_text(item, out, child)?;
            }
            out.push(']');
        }
        Value::Object(object) => {
            let raw = match spelling {
                Source(s) => Some(serde_json::from_str::<BTreeMap<String, &RawValue>>(s)?),
                _ => None,
            };
            out.push('{');
            for (index, (key, val)) in object.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&quoted_text(key));
                out.push_str(": ");
                let child = raw
                    .as_ref()
                    .map_or(spelling, |fields| Source(fields[key].get()));
                write_preference_text(val, out, child)?;
            }
            out.push('}');
        }
        Value::Number(n) if n.is_f64() => {
            let f = n.as_f64().unwrap();
            let integer = match spelling {
                Source("-0") => Some("0"),
                Source(s) if !s.contains(['.', 'e', 'E']) => Some(s),
                Candidate(s) => s
                    .get(out.len()..)
                    .and_then(|tail| possible_integer(f, tail)),
                _ => None,
            };
            if let Some(token) = integer {
                out.push_str(token);
                return Ok(());
            }
            // Python switches to scientific notation below 1e-4 and pads
            // the exponent to at least two digits.
            if (1e-9..1e-4).contains(&f.abs()) {
                let scientific = format!("{f:e}");
                let (mantissa, exponent) = scientific.split_once("e-").unwrap();
                out.push_str(&format!("{mantissa}e-{exponent:0>2}"));
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::Number(n) => out.push_str(&n.to_string()),
    }
    Ok(())
}

fn preference_text(value: &Value, candidate: Option<&str>) -> String {
    let mut rendered = String::new();
    let spelling = candidate.map_or(NumberSpelling::Parsed, NumberSpelling::Candidate);
    write_preference_text(value, &mut rendered, spelling)
        .expect("parsed values require no source JSON");
    rendered
}

/// Preserve the trainer's text for integer literals that would otherwise
/// round to floats in a local snapshot. Only normalize content[].text, never
/// metadata, tool arguments, or the user's source file.
pub fn prepare_dpo_snapshot(line: &str) -> serde_json::Result<Value> {
    use serde_json::value::RawValue;

    // Only floats at the integer boundaries or negative zero can have
    // lost an integer spelling. Ordinary records need no second parse.
    fn needs_source(value: &Value) -> bool {
        match value {
            Value::Number(n) if n.is_f64() => {
                let f = n.as_f64().unwrap();
                f <= i64::MIN as f64 || f >= u64::MAX as f64 || (f == 0.0 && f.is_sign_negative())
            }
            Value::Array(values) => values.iter().any(needs_source),
            Value::Object(fields) => fields.values().any(needs_source),
            _ => false,
        }
    }

    fn normalize(value: &mut Value, raw: &str, path: &[&str]) -> serde_json::Result<()> {
        if path.is_empty() {
            if needs_source(value) {
                let mut text = String::new();
                write_preference_text(value, &mut text, NumberSpelling::Source(raw))?;
                // Resolve both integers and genuine floats while the literal
                // is available. All consumers now see unambiguous text.
                *value = Value::String(text);
            }
        } else if let Some(items) = value.as_array_mut() {
            let source: Vec<&RawValue> = serde_json::from_str(raw)?;
            for (item, token) in items.iter_mut().zip(source) {
                normalize(item, token.get(), path)?;
            }
        } else if let Some(child) = value.get_mut(path[0]) {
            let fields: BTreeMap<String, &RawValue> = serde_json::from_str(raw)?;
            normalize(child, fields[path[0]].get(), &path[1..])?;
        }
        Ok(())
    }

    let mut row: Value = serde_json::from_str(line)?;
    if !needs_source(&row) {
        return Ok(row);
    }
    let trajectory = row["schema"] == "grad.trajectory/1"
        && row["group_id"].is_string()
        && matches!(row["role"].as_str(), Some("chosen" | "rejected"));
    if trajectory {
        normalize(&mut row, line, &["input", "messages", "content", "text"])?;
        normalize(&mut row, line, &["output", "turns", "content", "text"])?;
    } else if row.get("chosen").is_some() && row.get("rejected").is_some() {
        let prompt = if row.get("prompt").is_some() {
            "prompt"
        } else {
            "messages"
        };
        for key in [prompt, "chosen", "rejected"] {
            normalize(&mut row, line, &[key, "content", "text"])?;
        }
    }
    Ok(row)
}

fn preference_skip(
    prompt: &[Value],
    a: &[Value],
    b: &[Value],
    dpo_v5: bool,
) -> Result<Option<&'static str>> {
    if empty_response(a, dpo_v5) {
        return Ok(Some("record needs a non-empty 'chosen' response"));
    }
    if empty_response(b, dpo_v5) {
        return Ok(Some("record needs a non-empty 'rejected' response"));
    }
    // Match iter_pairs: discard blank pairs first, then validate every
    // completion turn. Assistant messages may themselves contain tool calls.
    if dpo_v5 && a.iter().chain(b).any(|turn| turn["role"] != "assistant") {
        return Err(invalid("DPO completions must be assistant turns."));
    }
    if prompt.is_empty() {
        return Ok(Some("record needs a prompt for its preference responses"));
    }
    if a == b {
        return Ok(Some("chosen and rejected responses are identical"));
    }
    Ok(None)
}

enum PreferencePrompt<'a> {
    Direct(&'a Value),
    Grouped(&'a [Value]),
}

fn check_preference_numbers(
    chosen: &Value,
    rejected: &Value,
    prompt: PreferencePrompt<'_>,
    usable: bool,
) -> Result<()> {
    fn ambiguous(value: &Value, other: &Value) -> bool {
        let Some(text) = other.as_str().filter(|s| s.len() >= 20) else {
            return false;
        };
        if value.is_string() || !text.as_bytes().iter().any(u8::is_ascii_digit) {
            return false;
        }
        preference_text(value, Some(text)) == text && preference_text(value, None) != text
    }
    // For a usable pair, try the longest possible shared prefix: it could
    // consume a reply. For a skipped direct pair, try the shortest nonempty
    // prefix instead. Matching the first turn can supply a missing prompt,
    // and each later ambiguous turn already provides distinct, nonblank
    // replies if left unmatched. No need to enumerate combinations.
    let mut alternative = None;
    for (i, (a, b)) in array(chosen).iter().zip(array(rejected)).enumerate() {
        if i > 0 && !usable && matches!(prompt, PreferencePrompt::Direct(_)) {
            break;
        }
        for (j, (x, y)) in array(&a["content"])
            .iter()
            .zip(array(&b["content"]))
            .enumerate()
        {
            if ambiguous(&x["text"], &y["text"]) || ambiguous(&y["text"], &x["text"]) {
                let (left, right) = alternative.get_or_insert_with(|| {
                    (
                        preference_messages(chosen, "assistant", true),
                        preference_messages(rejected, "assistant", true),
                    )
                });
                left[i]["content"][j]["text"] = right[i]["content"][j]["text"].clone();
            }
        }
    }
    let Some((left, right)) = alternative else {
        return Ok(());
    };
    // Trajectory outputs already exclude the prompt. Direct pairs must
    // undergo the same prefix removal as the ordinary spelling.
    let alternate_skip = match prompt {
        PreferencePrompt::Direct(record) => {
            let (p, a, b) = split_pair(record, true, left, right);
            preference_skip(&p, &a, &b, true)?
        }
        PreferencePrompt::Grouped(p) => preference_skip(p, &left, &right, true)?,
    };
    // Two unusable interpretations can have different skip reasons.
    if alternate_skip.is_none() != usable {
        return Err(invalid(
            "Quote large numbers in DPO text parts as strings to preserve their exact digits.",
        ));
    }
    Ok(())
}

// Normalize text parts once, before prefix matching, pair comparison and token
// estimation. Keep the original representation when replaying earlier rules.
fn preference_messages(value: &Value, role: &str, dpo_v5: bool) -> Vec<Value> {
    let mut turns = messages(value, role);
    if dpo_v5 {
        for turn in &mut turns {
            if let Some(parts) = turn.get_mut("content").and_then(Value::as_array_mut) {
                for part in parts {
                    if let Some(v) = part.get_mut("text").filter(|v| !v.is_string()) {
                        *v = Value::String(preference_text(v, None));
                    }
                }
            }
        }
    }
    turns
}

// Match iter_pairs after removing the shared prompt. Empty text can still
// accompany a tool call or a reasoning-only completion.
fn empty_response(turns: &[Value], dpo_v5: bool) -> bool {
    turns.is_empty()
        || (dpo_v5
            && turns.iter().all(|turn| {
                text(turn).trim().is_empty()
                    && array(&turn["tool_calls"]).is_empty()
                    && ["reasoning_content", "reasoning"]
                        .iter()
                        .all(|key| turn[key].as_str().is_none_or(|s| s.trim().is_empty()))
            }))
}

/// Full conversation preference pairs can include the prompt on both sides.
fn split_pair(
    r: &Value,
    dpo_v5: bool,
    chosen: Vec<Value>,
    rejected: Vec<Value>,
) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    let mut n = chosen
        .iter()
        .zip(&rejected)
        .take_while(|(a, b)| a == b)
        .count();
    let prompt = r.get("prompt").or_else(|| {
        r.get("messages")
            .filter(|history| !dpo_v5 || !array(history).is_empty())
    });
    let identical = dpo_v5 && n == chosen.len() && n == rejected.len();
    if identical || (prompt.is_some() && n == chosen.len().min(rejected.len())) {
        while n > 0 && chosen[n - 1]["role"] == "assistant" {
            n -= 1;
        }
    }
    let Some(prompt) = prompt else {
        return (
            chosen[..n].to_vec(),
            chosen.into_iter().skip(n).collect(),
            rejected.into_iter().skip(n).collect(),
        );
    };
    let mut prompt = preference_messages(prompt, "user", dpo_v5);
    let prefix = &chosen[..n];
    if n > 0
        && n < chosen.len().min(rejected.len())
        && (prefix.iter().any(|m| m["role"] != "assistant")
            || (!prompt.is_empty() && prefix.starts_with(&prompt)))
    {
        if prefix.iter().any(|m| m["role"] == "system") {
            prompt.clear();
        } else {
            prompt.truncate(prompt.iter().take_while(|m| m["role"] == "system").count());
        }
        prompt.extend_from_slice(prefix);
    } else if chosen.starts_with(&prompt) && rejected.starts_with(&prompt) {
        n = prompt.len();
    } else {
        n = 0;
    }
    (
        prompt,
        chosen.into_iter().skip(n).collect(),
        rejected.into_iter().skip(n).collect(),
    )
}

#[derive(Default)]
pub struct Counts {
    pub items: usize,
    pub usable: usize,
    pub billable: Option<usize>,
    pub router_summary: Value,
    pub tokens: usize,
    pub trained: usize,
    pub truncated: usize,
    pub longest: usize,
    pub eval_tokens: usize,
    pub limit: usize,
    /// GRPO image prompts estimated not to fit: the trainer skips such a prompt whole
    /// instead of truncating it. Kept out of `items`/`tokens`/`trained` (see `measure`).
    pub image_over: usize,
    image_over_eval: usize,
    image_over_tokens: usize,
    image_over_trained: usize,
    assistants: usize,
    reasoning: bool,
}

impl Counts {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            ..Self::default()
        }
    }
    fn add(&mut self, seq: Tokens, eval: bool) {
        self.longest = self.longest.max(seq.total);
        if eval {
            self.eval_tokens += seq.total.min(self.limit);
            return;
        }
        self.tokens += seq.total.min(self.limit);
        self.trained += seq.trained.min(self.limit);
        self.truncated += usize::from(seq.total > self.limit);
        self.assistants += seq.assistants;
        self.reasoning |= seq.reasoning;
    }

    fn preference(
        &mut self,
        render: &Renderer,
        prompt: &[Value],
        a: &[Value],
        b: &[Value],
        eval: bool,
        dpo_v5: bool,
    ) -> Result<Option<&'static str>> {
        if let Some(reason) = preference_skip(prompt, a, b, dpo_v5)? {
            return Ok(Some(reason));
        }
        self.items += usize::from(!eval);
        for side in [a, b] {
            self.add(render.chat(&[prompt, side].concat(), &[])?, eval);
        }
        Ok(None)
    }

    fn grpo(
        &mut self,
        render: &Renderer,
        r: &Value,
        recipe: &Recipe,
        eval: bool,
    ) -> Result<Option<&'static str>> {
        let mut prompt = grpo_prompt(r);
        if !prompt.iter().any(|m| m["role"] == "user") {
            return Ok(Some("record has no user prompt"));
        }
        if !matches!(
            recipe.validator.as_deref(),
            Some("json" | "json_valid" | "json_fenced" | "non_empty" | "regex")
        ) && !has_reference(r)
        {
            return Ok(Some(
                "record has no verifiable expected_output (or assistant answer)",
            ));
        }
        if let Some(system) = &recipe.system_prompt {
            if prompt[0]["role"] == "system" {
                prompt[0]["content"] = json!(format!("{system}\n\n{}", text(&prompt[0])));
            } else {
                prompt.insert(0, json!({"role":"system","content":system}));
            }
        }
        let rendered = render.chat(&prompt, &[])?;
        let p = rendered.total + 3;
        let raw = p + recipe.max_tokens.unwrap_or(1024);
        let seq = raw.min(self.limit);
        if rendered.has_media && raw > self.limit {
            // An estimate only: the trainer measures processor-expanded image tokens.
            if eval {
                self.image_over_eval += 1;
            } else {
                let passes = if recipe.kl_coef == Some(0.) { 2 } else { 3 };
                let factor = passes * recipe.group_size.unwrap_or(8);
                self.image_over += 1;
                self.image_over_tokens += factor * seq;
                self.image_over_trained += factor * seq.saturating_sub(p);
            }
            return Ok(None);
        }
        if eval {
            self.eval_tokens += seq;
        } else {
            let passes = if recipe.kl_coef == Some(0.) { 2 } else { 3 };
            let factor = passes * recipe.group_size.unwrap_or(8);
            self.tokens += factor * seq;
            self.trained += factor * seq.saturating_sub(p);
            self.truncated += usize::from(raw > self.limit);
            self.items += 1;
        }
        Ok(None)
    }
    fn embedding(&mut self, r: &Value, recipe: &Recipe, cpt: f64, eval: bool) -> bool {
        let query = r["query"]
            .as_str()
            .or_else(|| r["prompt"].as_str())
            .unwrap_or_default();
        let doc = r["positive"].as_str().unwrap_or_default();
        if query.trim().is_empty() || doc.trim().is_empty() {
            return false;
        }
        self.items += usize::from(!eval);
        let qp = recipe.query_prefix.as_deref().unwrap_or_default();
        let dp = recipe.doc_prefix.as_deref().unwrap_or_default();
        let negatives = array(&r["negatives"])
            .iter()
            .filter_map(Value::as_str)
            .filter(|s| !s.trim().is_empty() && *s != doc)
            .map(|s| (dp, s));
        let mut truncated = false;
        for (prefix, body) in [(qp, query), (dp, doc)].into_iter().chain(negatives) {
            let raw = text_tokens(&format!("{prefix}{body}"), cpt) + 2;
            truncated |= raw > self.limit;
            let total = raw.min(self.limit);
            self.add(
                Tokens {
                    total,
                    trained: total,
                    ..Tokens::default()
                },
                eval,
            );
        }
        self.truncated += usize::from(!eval && truncated);
        true
    }
}

#[derive(Default)]
struct Group<'a> {
    chosen: Vec<&'a Value>,
    rejected: Vec<&'a Value>,
}

pub fn measure(
    recipe: &Recipe,
    model: &Value,
    records: &[Value],
    split: &Split,
    warnings: &mut Vec<String>,
) -> Result<Counts> {
    measure_rows(recipe, model, records, split, warnings, None)
}

pub(super) fn measure_rows(
    recipe: &Recipe,
    model: &Value,
    records: &[Value],
    split: &Split,
    warnings: &mut Vec<String>,
    mut snapshot: Option<&mut dyn Iterator<Item = Result<Value>>>,
) -> Result<Counts> {
    let mut render = Renderer::new(recipe, model)?;
    let limit = recipe
        .max_seq_len
        .unwrap_or_else(|| model["max_context_tokens"].as_u64().unwrap() as usize);
    let image_distill = recipe.image_grid && recipe.off_policy();
    let answer_tokens = if image_distill {
        let (cap, estimate) = crate::distill::answer_lengths(recipe, records, render.cpt);
        cap.min(estimate)
    } else {
        0
    };
    render.train_limit = (recipe.sft_v3 || image_distill).then_some(limit);
    let mut counts = Counts::new(limit);
    let mut uncertain = Counts::new(limit);
    let mut empty_answers = 0;
    let mut examples = Vec::new();
    let mut reasons = Vec::new();
    let mut groups = BTreeMap::new();
    for (i, &eval) in split.held.iter().enumerate() {
        let row;
        let r = if let Some(source) = &mut snapshot {
            row = source
                .next()
                .ok_or_else(|| invalid("Incomplete training snapshot"))??;
            &row
        } else {
            &records[i]
        };
        let reason = match recipe.kind.as_str() {
            "grpo" => counts.grpo(&render, r, recipe, eval)?,
            "embedding" => {
                if counts.embedding(r, recipe, render.cpt, eval) {
                    None
                } else {
                    Some("record needs non-empty 'query' and 'positive'")
                }
            }
            "dpo" | "reward" => {
                let group_id = records[i]["group_id"]
                    .as_str()
                    .filter(|_| r["role"] == "chosen" || r["role"] == "rejected")
                    .filter(|_| !recipe.dpo_v5 || r["schema"] == "grad.trajectory/1");
                if !(recipe.dpo_v5 && group_id.is_some())
                    && r.get("chosen").is_some()
                    && r.get("rejected").is_some()
                    && (r.get("prompt").is_some()
                        || r.get("messages").is_some()
                        || (r["chosen"].is_array() && r["rejected"].is_array()))
                {
                    let (p, a, b) = split_pair(
                        r,
                        recipe.dpo_v5,
                        preference_messages(&r["chosen"], "assistant", recipe.dpo_v5),
                        preference_messages(&r["rejected"], "assistant", recipe.dpo_v5),
                    );
                    let skipped = counts.preference(&render, &p, &a, &b, eval, recipe.dpo_v5)?;
                    if recipe.dpo_v5 {
                        check_preference_numbers(
                            &r["chosen"],
                            &r["rejected"],
                            PreferencePrompt::Direct(r),
                            skipped.is_none(),
                        )?;
                    }
                    // Older rules counted skipped rows as usable.
                    skipped.filter(|_| recipe.dpo_v5)
                } else if let Some(score) =
                    recipe.rubric.as_ref().and_then(|k| r["scores"][k].as_f64())
                {
                    if !(0.0..=1.0).contains(&score) {
                        return Err(invalid("Reward scores must be in [0, 1]"));
                    }
                    let chat = conversation(r);
                    if has_target(&chat) {
                        counts.items += usize::from(!eval);
                        counts.add(render.chat(&chat, &[])?, eval);
                        None
                    } else {
                        Some("record has no assistant answer")
                    }
                } else if let Some(id) = group_id {
                    let group = groups.entry((id, eval)).or_insert_with(Group::default);
                    if r["role"] == "chosen" {
                        group.chosen.push(&records[i]);
                    } else {
                        group.rejected.push(&records[i]);
                    }
                    continue;
                } else {
                    Some("record is neither a {prompt, chosen, rejected} pair nor a chosen/rejected trajectory")
                }
            }
            "distill" if image_distill => {
                let mut chat = labeling_prompt(r);
                // After labeling, split_answer strips the trailing assistant run.
                // An empty or assistant-only history leaves no student prompt.
                if chat.iter().all(|turn| turn["role"] == "assistant") {
                    Some("record has no user prompt")
                } else {
                    // label_records appends the teacher's answer after this history.
                    // It does not copy the teacher request's tool declarations.
                    for turn in &mut chat {
                        if turn["role"] == "assistant" && !turn["train"].is_boolean() {
                            turn["train"] =
                                json!(recipe.train_on.as_deref() == Some("all_assistant"));
                        }
                    }
                    let mut tokens = render.chat(&chat, &[])?;
                    let prefix = tokens.total + 3;
                    tokens.trained += answer_tokens.min(limit.saturating_sub(prefix));
                    tokens.total = prefix + answer_tokens;
                    if tokens.media_cut || tokens.trained == 0 {
                        uncertain.usable += 1;
                        uncertain.items += usize::from(!eval);
                        uncertain.add(tokens, eval);
                    } else {
                        counts.items += usize::from(!eval);
                        counts.add(tokens, eval);
                    }
                    None
                }
            }
            _ => {
                let chat = conversation(r);
                let (tokens, reason) = if chat.is_empty() {
                    (
                        Tokens {
                            total: 16,
                            trained: 8,
                            ..Tokens::default()
                        },
                        Some("record has no prompt (a user or system turn before the answer)"),
                    )
                } else {
                    let tokens = render.chat(&chat, array(&r["tools"]))?;
                    let reason = match recipe.kind.as_str() {
                        "distill" => {
                            if grpo_prompt(r).iter().any(|m| m["role"] == "user") {
                                None
                            } else {
                                Some("record has no user prompt")
                            }
                        }
                        "cartridge" => {
                            if chat
                                .iter()
                                .rev()
                                .find(|m| m["role"] != "assistant")
                                .is_some_and(|m| m["role"] == "user")
                            {
                                None
                            } else {
                                Some("record has no user question as its last prompt turn")
                            }
                        }
                        _ if recipe.sft_v3 && !tokens.has_loss => {
                            Some("record has no trained assistant tokens")
                        }
                        _ if recipe.sft_v3 && tokens.empty_answer => {
                            empty_answers += 1;
                            None
                        }
                        _ if !recipe.sft_v3 && !has_target(&chat) => {
                            Some("record has no assistant answer (an assistant turn, completion or expected_output) to train on")
                        }
                        _ => None,
                    };
                    (tokens, reason)
                };
                // Only tokenization can confirm truncation. Keep these records eligible,
                // but estimate the schedule using rows likely to survive when possible.
                if recipe.sft_v3 && reason.is_none() && (tokens.trained == 0 || tokens.media_cut) {
                    uncertain.usable += 1;
                    uncertain.items += usize::from(!eval);
                    uncertain.add(tokens, eval);
                } else if !recipe.sft_v3 || reason.is_none() {
                    // auto@2 counted even skipped rows. Preserve its exact schedule for replay.
                    counts.items += usize::from(!eval);
                    counts.add(tokens, eval);
                }
                reason
            }
        };
        if let Some(reason) = reason {
            if reasons.len() < 3 && !reasons.contains(&reason) {
                reasons.push(reason);
            }
            if examples.len() < 3 {
                examples.push(
                    r["id"]
                        .as_str()
                        .map_or_else(|| format!("'#{i}'"), |id| format!("'{id}'")),
                );
            }
        } else {
            counts.usable += 1;
        }
    }
    // A usable trajectory group counts once, but skip warnings count source rows.
    let mut paired_rows = 0;
    for ((id, eval), group) in groups {
        let mut reason = "trajectory group needs one chosen and at least one rejected side";
        if let [winner] = group.chosen.as_slice() {
            let mut valid = 0;
            let prompt = preference_messages(&winner["input"]["messages"], "user", recipe.dpo_v5);
            let chosen =
                preference_messages(&winner["output"]["turns"], "assistant", recipe.dpo_v5);
            for loser in &group.rejected {
                if recipe.dpo_v5
                    && prompt != preference_messages(&loser["input"]["messages"], "user", true)
                {
                    return Err(invalid(format!(
                        "Preference group '{id}' has different prompts on each side."
                    )));
                }
                let skipped = counts.preference(
                    &render,
                    &prompt,
                    &chosen,
                    &preference_messages(&loser["output"]["turns"], "assistant", recipe.dpo_v5),
                    eval,
                    recipe.dpo_v5,
                )?;
                if recipe.dpo_v5 {
                    check_preference_numbers(
                        &winner["output"]["turns"],
                        &loser["output"]["turns"],
                        PreferencePrompt::Grouped(&prompt),
                        skipped.is_none(),
                    )?;
                }
                match skipped {
                    Some(skipped) if recipe.dpo_v5 => reason = skipped,
                    _ => valid += 1,
                }
            }
            if valid > 0 {
                counts.usable += 1;
                paired_rows += valid;
                if valid == group.rejected.len() {
                    continue;
                }
            }
        }
        if examples.len() < 3 {
            examples.push(format!("'{id}'"));
        }
        if reasons.len() < 3 && !reasons.contains(&reason) {
            reasons.push(reason);
        }
    }
    if uncertain.usable > 0 {
        let longest = counts.longest.max(uncertain.longest);
        let basis = if counts.items == 0 && uncertain.items > 0 {
            counts = Counts {
                usable: counts.usable,
                eval_tokens: counts.eval_tokens + uncertain.eval_tokens,
                ..uncertain
            };
            "All eligible training rows are uncertain, so estimates include them. Training may have no usable examples."
        } else {
            counts.assistants += uncertain.assistants;
            counts.reasoning |= uncertain.reasoning;
            counts.truncated += uncertain.truncated;
            "Step and token estimates exclude those rows."
        };
        counts.longest = longest;
        warnings.push(format!(
            "{} of {} records may lose all trained tokens or part of their media at the {limit}-token limit. {basis} The trainer checks the actual tokenization.",
            uncertain.usable, records.len()
        ));
    }
    if counts.image_over > 0 {
        let over = counts.image_over;
        let basis = if counts.items == 0 {
            counts.items = over;
            counts.tokens += counts.image_over_tokens;
            counts.trained += counts.image_over_trained;
            "All eligible training rows are among them, so estimates include them. Training may have no usable examples."
        } else {
            "Step and token estimates exclude them."
        };
        warnings.push(format!(
            "{over} training image records are estimated to exceed {limit} tokens including max_tokens. GRPO skips an image prompt that does not fit instead of truncating it, so usable records, steps and tokens may be lower. {basis} The trainer checks the actual image token counts."
        ));
    }
    if counts.image_over_eval > 0 {
        warnings.push(format!(
            "{} held-out image records are estimated to exceed {limit} tokens including max_tokens and would be left out of evaluation. The trainer checks the actual image token counts.",
            counts.image_over_eval
        ));
    }
    if empty_answers > 0 {
        warnings.push(format!("{empty_answers} records have empty assistant answers. Training on the end-of-turn token can teach the model to return an empty reply."));
    }
    if recipe.validate_dpo_rows {
        // A held-out group can be the only valid pair. Explain the rejected
        // rows even when the automatic split leaves nothing for training.
        counts.usable += paired_rows;
        if !examples.is_empty() {
            return Err(invalid(format!(
                "Only {} of {} records are usable by dpo ({}); for example {}.",
                counts.usable,
                records.len(),
                reasons.join("; "),
                examples.join(", ")
            )));
        }
    }
    if counts.usable == 0 || counts.items == 0 {
        return Err(invalid(format!(
            "No usable training examples for '{}': {}",
            recipe.kind,
            reasons.join("; ")
        )));
    }
    if !examples.is_empty() {
        warnings.push(format!(
            "{} of {} records cannot be used by '{}' and will be skipped ({}); for example {}.",
            records.len() - counts.usable - paired_rows,
            records.len(),
            recipe.kind,
            reasons.join("; "),
            examples.join(", ")
        ));
    }
    split.warn_if_empty(warnings);
    if recipe.kind == "sft"
        && recipe.thinking.as_deref().unwrap_or("auto") == "auto"
        && counts.assistants > 0
        && !counts.reasoning
    {
        let id = model["id"].as_str().unwrap();
        warnings.push(format!("Training thinking model '{id}' with thinking='auto', but 0% of assistant turns contain <think> reasoning. Pass thinking='off' if non-thinking answers are intended, or verify your traces include <think>...</think> reasoning."));
    }
    Ok(counts)
}

#[test]
fn splits_match_shared_trainer_fixtures() {
    let fixtures =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../server/trainer/tests/fixtures");
    let read = |file| -> Vec<Value> {
        serde_json::from_slice(&std::fs::read(fixtures.join(file)).unwrap()).unwrap()
    };
    let cases = read("split_parity_records.json");
    let expected = read("split_parity_expected.json");
    assert_eq!(cases.len(), expected.len());
    for (case, expected) in cases.iter().zip(expected) {
        let request = Request::parse(&json!({
            "name":"parity","dataset":"fixture",
            "recipe":{"kind":case["kind"].as_str().unwrap_or("sft"),"model":"test/tiny-qwen3"},
            "split":case["options"]
        }))
        .unwrap();
        let split = Split::new(&request, case["records"].as_array().unwrap());
        let (eval, train): (Vec<_>, Vec<_>) = (0..split.held.len()).partition(|&i| split.held[i]);
        assert_eq!(
            json!({"train": train, "eval":eval}),
            expected,
            "{}",
            case["options"]
        );
    }
}

#[test]
fn memory_plan_includes_held_out_examples_without_changing_training_counts() {
    let mut counts = Counts::new(1024);
    counts.add(
        Tokens {
            total: 42,
            ..Default::default()
        },
        false,
    );
    counts.add(
        Tokens {
            total: 4096,
            ..Default::default()
        },
        true,
    );
    assert_eq!(counts.longest, 4096);
    assert_eq!(counts.tokens, 42);
    assert_eq!(counts.eval_tokens, 1024);
}
