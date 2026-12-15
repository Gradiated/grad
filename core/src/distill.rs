//! Meter the student and its colocated teacher in student-price tokens.
use crate::{
    invalid,
    records::{conversation, reference, Counts, Split},
    render::{text_tokens, Renderer},
    request::Recipe,
    schedule::round,
    Result, CATALOG,
};
use serde_json::{json, Value};

pub struct Teacher {
    pub summary: Value,
    pub cost: f64,
    pub memory: Value,
}

pub fn resolve(
    r: &Recipe,
    model: &Value,
    params: &mut Value,
    records: &[Value],
    split: &Split,
    counts: &mut Counts,
    warnings: &mut Vec<String>,
) -> Result<Teacher> {
    let mut result = Teacher {
        summary: Value::Null,
        cost: 0.,
        memory: model["min_gpu_memory_gb"].clone(),
    };
    let Some(id) = params["teacher"].as_str().map(str::to_owned) else {
        return Ok(result);
    };
    let teacher = CATALOG
        .iter()
        .find(|m| m["id"] == id && m["family"] == "llm")
        .ok_or_else(|| invalid(format!("Unknown teacher model '{id}'")))?;
    if teacher != model {
        if let Some(base) = result.memory.as_f64() {
            let memory =
                (base + teacher["profile"]["weights_gb"].as_f64().unwrap() + 2.).ceil() as usize;
            if memory > 79 {
                return Err(invalid(format!(
                    "Student and teacher together require {memory} GiB. Pick a smaller teacher."
                )));
            }
            result.memory = json!(memory);
        }
    }
    if r.kind != "distill" {
        return Ok(result);
    }
    if teacher["template_revision"] != model["template_revision"] {
        return Err(invalid("Student and teacher must share a tokenizer"));
    }
    if teacher == model && r.context_text.is_none() {
        return Err(invalid(
            "A teacher identical to the student requires recipe.context_text",
        ));
    }
    if let (Some(t), Some(s)) = (
        teacher["param_billions"].as_f64(),
        model["param_billions"].as_f64(),
    ) {
        if t < s {
            warnings.push(format!("Teacher '{id}' is smaller than the student '{}'; distillation usually copies a larger model.",model["id"].as_str().unwrap()));
        }
    }
    let render = Renderer::new(r, model)?;
    let max_new = r
        .rollout
        .as_ref()
        .and_then(|roll| roll.max_new_tokens.as_ref())
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or_else(|| {
            let mut lengths: Vec<_> = records
                .iter()
                .filter_map(reference)
                .filter(|s| !s.trim().is_empty())
                .map(|s| text_tokens(&s, render.cpt) + 1)
                .collect();
            if lengths.is_empty() {
                return 256;
            }
            lengths.sort_unstable();
            (lengths[lengths.len() * 95 / 100].div_ceil(32) * 32).clamp(32, 1024)
        });
    let context = text_tokens(r.context_text.as_deref().unwrap_or_default(), render.cpt);
    let mut student_tokens = 0;
    let mut teacher_tokens = 0;
    let epochs = r.epochs.unwrap_or(1);
    for (record, &eval) in records.iter().zip(&split.held) {
        let mut prompt = conversation(record);
        while prompt.last().is_some_and(|m| m["role"] == "assistant") {
            prompt.pop();
        }
        if !prompt.iter().any(|m| m["role"] == "user") {
            continue;
        }
        let tokens = render.chat(&prompt, &[])?.total + 3 + max_new;
        if eval {
            teacher_tokens += 2 * (tokens + context);
        } else {
            student_tokens += 2 * tokens * epochs;
            teacher_tokens += (tokens + context) * epochs;
        }
    }
    let teacher_price = teacher["price_per_million_tokens_usd"].as_f64().unwrap();
    let ratio = teacher_price / model["price_per_million_tokens_usd"].as_f64().unwrap();
    counts.billable = Some(student_tokens + (teacher_tokens as f64 * ratio).ceil() as usize);
    params["rollout"] = json!({"kind":"on_policy","max_new_tokens":max_new});
    params["teacher_token_weight"] = json!(format!("{ratio:.5e}").parse::<f64>().unwrap());
    result.cost = round(teacher_tokens as f64 / 1e6 * teacher_price, 6);
    result.summary = json!({
        "model": id,
        "price_per_million_tokens": teacher["price_per_million_tokens_usd"],
        "estimated_tokens": teacher_tokens,
        "estimated_cost_usd": result.cost,
    });
    Ok(result)
}
