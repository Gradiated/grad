//! File inspection and planning never require a profile, a server, or a trainer.
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

use serde_json::{json, Value};

use crate::{
    output::{CliError, CliResult, Out},
    tui::inline::sanitize_inline_text,
};

pub(super) fn is_path(input: &str) -> bool {
    // Preserve the existing `datasets inspect NAME` alias. Never send a missing
    // path to the API even if it happens to contain a legal dataset name.
    input.contains(['/', '\\']) || input.ends_with(".jsonl") || Path::new(input).is_file()
}

// A local snapshot serializes parsed Values. Inspect the source token before
// an out-of-range integer can become a float and change the trainer's text.
// Arrays are transparent in the path. Inside a text part, check nested values
// too, but never treat quoted digits, object keys or floats as integers.
fn wide_integer(raw: &str, path: &[&str]) -> serde_json::Result<bool> {
    use serde_json::value::RawValue;

    match raw.as_bytes().first() {
        Some(b'{') => {
            let fields: BTreeMap<String, &RawValue> = serde_json::from_str(raw)?;
            for (key, value) in fields {
                let rest = match path.split_first() {
                    Some((name, rest)) if key == *name => rest,
                    Some(_) => continue,
                    None => path,
                };
                if wide_integer(value.get(), rest)? {
                    return Ok(true);
                }
            }
        }
        Some(b'[') => {
            for item in serde_json::from_str::<Vec<&RawValue>>(raw)? {
                if wide_integer(item.get(), path)? {
                    return Ok(true);
                }
            }
        }
        Some(b'-' | b'0'..=b'9') if path.is_empty() && !raw.contains(['.', 'e', 'E']) => {
            return Ok(serde_json::from_str::<serde_json::Number>(raw)?.is_f64());
        }
        _ => {}
    }
    Ok(false)
}

fn check_dpo_snapshot(line: &str, row: &Value, n: usize) -> CliResult<()> {
    // The shortest overflowing integer is -9223372036854775809.
    if !line
        .split(|c: char| !c.is_ascii_digit())
        .any(|digits| digits.len() >= 19)
    {
        return Ok(());
    }
    let trajectory = row["schema"] == "grad.trajectory/1"
        && row["group_id"].is_string()
        && matches!(row["role"].as_str(), Some("chosen" | "rejected"));
    let paths: &[&[&str]] = if trajectory {
        &[
            &["input", "messages", "content", "text"],
            &["output", "turns", "content", "text"],
        ]
    } else if row.get("chosen").is_some() && row.get("rejected").is_some() {
        let prompt = if row.get("prompt").is_some() {
            "prompt"
        } else {
            "messages"
        };
        &[
            &[prompt, "content", "text"],
            &["chosen", "content", "text"],
            &["rejected", "content", "text"],
        ]
    } else {
        return Ok(());
    };
    for path in paths {
        if wide_integer(line.trim(), path)
            .map_err(|_| CliError::usage(format!("Line {n}: invalid DPO content")))?
        {
            return Err(CliError::usage(format!("Line {n}: Quote large numbers in DPO text parts as strings to preserve their exact digits.")));
        }
    }
    Ok(())
}

pub(crate) fn rows(path: &Path) -> CliResult<impl Iterator<Item = CliResult<(usize, Value)>>> {
    checked_rows(path, false)
}

fn checked_rows(
    path: &Path,
    dpo_snapshot: bool,
) -> CliResult<impl Iterator<Item = CliResult<(usize, Value)>>> {
    let file = File::open(path)
        .map_err(|e| CliError::usage(format!("Cannot open {}: {e}", path.display())))?;
    Ok(BufReader::new(file)
        .lines()
        .enumerate()
        .filter_map(move |(i, line)| {
            let n = i + 1;
            let line = match line {
                Ok(line) if line.trim().is_empty() => return None,
                Ok(line) => line,
                Err(error) => return Some(Err(CliError::usage(format!("Line {n}: {error}")))),
            };
            let row = serde_json::from_str(&line)
                .map_err(|e| CliError::usage(format!("Line {n}: invalid JSON ({e})")))
                .and_then(|row| {
                    grad_core::validate_record(&row)
                        .map_err(|error| CliError::usage(format!("Line {n}: {error}")))?;
                    if dpo_snapshot {
                        check_dpo_snapshot(&line, &row, n)?;
                    }
                    Ok((n, row))
                });
            Some(row)
        }))
}

fn nonempty(records: usize) -> CliResult {
    if records == 0 {
        Err(CliError::usage("The file contains no records"))
    } else {
        Ok(())
    }
}

pub(crate) fn read_records(path: &Path, dpo_snapshot: bool) -> CliResult<Vec<Value>> {
    let records = checked_rows(path, dpo_snapshot)?
        .map(|result| result.map(|(_, row)| row))
        .collect::<CliResult<Vec<_>>>()?;
    nonempty(records.len())?;
    Ok(records)
}

pub(super) fn inspect(out: &Out, path: &Path) -> CliResult {
    let mut fields = BTreeMap::<String, usize>::new();
    let mut records = 0;
    let mut messages = 0;
    for result in rows(path)? {
        let (_, row) = result?;
        records += 1;
        if let Some(fields_in_row) = row.as_object() {
            for name in fields_in_row.keys() {
                *fields.entry(name.clone()).or_default() += 1;
            }
        }
        messages += row["messages"].as_array().map_or(0, Vec::len);
    }
    nonempty(records)?;
    out.kv(&[
        ("records", records.to_string()),
        ("chat messages", messages.to_string()),
    ]);
    out.table(
        &["field", "records present"],
        fields
            .iter()
            .map(|(key, n)| vec![key.clone(), n.to_string()])
            .collect(),
    );
    out.done(&json!({"records":records,"chat_messages":messages,"field_counts":fields}))
}

fn plan(records: &[Value], recipe: &str, model: Option<&str>) -> CliResult<Value> {
    let mut request = json!({"name":"preview","dataset":"local","recipe":{"kind":recipe}});
    if let Some(id) = model {
        request["recipe"]["model"] = id.into();
    }
    grad_core::plan_for_validation(&request, records)
        .map_err(|e| CliError::usage(sanitize_inline_text(&e.to_string())))
}

pub(super) fn validate(
    out: &Out,
    path: &Path,
    recipe: Option<&str>,
    model: Option<&str>,
) -> CliResult {
    let Some(kind) = recipe else {
        let mut count = 0;
        for result in rows(path)? {
            result?;
            count += 1;
        }
        nonempty(count)?;
        out.line(format!("{count} records passed schema validation"));
        return out.done(&json!({"records":count, "valid":true}));
    };
    let records = read_records(path, false)?;
    let plan = plan(&records, kind, model)?;
    let count = records.len();
    let usable = plan["usable_records"].as_u64().unwrap_or_default();
    if usable < count as u64 {
        return Err(CliError::usage(format!(
            "Only {usable} of {count} records are usable by {kind}"
        ))
        .hint("Review the record shapes or select a different recipe."));
    }
    if kind == "sft" {
        out.line(format!("{count} records passed SFT validation. The trainer checks which targets fit after tokenization."));
    } else {
        out.line(format!("All {count} records are usable by {kind}"));
    }
    for warning in plan["warnings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        out.line(sanitize_inline_text(warning));
    }
    out.done(
        &json!({"records":count,"valid":true,"recipe":kind,"model":plan["resolved_config"]["model"],
        "usable_records":usable,"warnings":plan["warnings"]}),
    )
}

pub(super) fn preview(
    out: &Out,
    path: &Path,
    recipe: &str,
    model: Option<&str>,
    limit: usize,
) -> CliResult {
    let mut options = json!({"kind": recipe});
    if let Some(id) = model {
        options["model"] = id.into();
    }
    let mut samples = Vec::new();
    for result in rows(path)?.take(limit) {
        let (line, row) = result?;
        let mut sample = grad_core::preview_options(&row, &options)
            .map_err(|error| CliError::usage(format!("Line {line}: {error}")))?;
        let tokens = sample["estimated_tokens"].as_u64().unwrap_or_default();
        let trained = sample["estimated_trained_tokens"]
            .as_u64()
            .unwrap_or_default();
        sample["estimated_trained_fraction"] = json!(trained as f64 / tokens.max(1) as f64);
        sample["record"] = row;
        sample["line"] = line.into();
        samples.push(sample);
    }
    nonempty(samples.len())?;
    let model = samples[0]["model"].as_str().unwrap_or_default();
    out.line(format!(
        "Preview for {recipe} on {model}. Token counts are estimates per example."
    ));
    for sample in &samples {
        let fraction = sample["estimated_trained_fraction"]
            .as_f64()
            .unwrap_or_default();
        out.line(format!(
            "Line {}  ~{} tokens  ~{:.1}% trained",
            sample["line"],
            sample["estimated_tokens"],
            fraction * 100.
        ));
        if let Some(segments) = sample["segments"].as_array() {
            for segment in segments {
                let kind = if segment["train"] == true {
                    "train"
                } else {
                    "context"
                };
                let text = segment["text"].as_str().unwrap_or_default();
                out.line(format!(
                    "  {kind:7}  ~{} tokens  {}",
                    segment["estimated_tokens"],
                    excerpt(text),
                ));
            }
        } else {
            out.line(excerpt(&sample["record"].to_string()));
        }
    }
    out.done(&json!({"recipe":recipe,"model":model,"examples":samples}))
}

fn excerpt(text: &str) -> String {
    // Template boundaries can be just a newline. Show those tokens explicitly
    // and still strip terminal control codes from user-provided data.
    let text = sanitize_inline_text(&text.replace('\n', "\\n").replace('\t', "\\t"));
    let mut clipped: String = text.chars().take(500).collect();
    if clipped.len() < text.len() {
        clipped.push('…');
    }
    clipped
}

/// Both direct and remote SFT train from the exact records that passed validation.
pub(crate) fn snapshot(path: &Path, output: &mut impl std::io::Write) -> CliResult<u64> {
    write_snapshot(path, output, |_, _| Ok(()))
}

// Dataset storage merges rows on ID. Direct training has always accepted
// repeated IDs and must retain identical input bytes when resuming.
pub(crate) fn workspace_snapshot(path: &Path, output: &mut impl std::io::Write) -> CliResult<u64> {
    let mut ids = std::collections::HashSet::new();
    write_snapshot(path, output, |index, record| {
        let key = record["id"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("row:{index}"));
        if !ids.insert(key) {
            return Err(CliError::usage(
                "Duplicate record ID. Give each training row a unique ID.",
            ));
        }
        Ok(())
    })
}

fn write_snapshot(
    path: &Path,
    output: &mut impl std::io::Write,
    mut check: impl FnMut(u64, &Value) -> CliResult,
) -> CliResult<u64> {
    let mut count = 0;
    for row in rows(path)? {
        let (_, record) = row?;
        check(count, &record)?;
        serde_json::to_writer(&mut *output, &record).map_err(std::io::Error::other)?;
        output.write_all(b"\n")?;
        count += 1;
    }
    output.flush()?;
    if count == 0 {
        return Err(CliError::usage("The file contains no records"));
    }
    Ok(count)
}

#[test]
fn repeated_ids_are_only_rejected_for_workspace_staging() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("input.jsonl");
    let row = serde_json::json!({"id":"same","messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]});
    std::fs::write(&path, format!("{row}\n{row}\n")).unwrap();
    assert_eq!(snapshot(&path, &mut Vec::new()).unwrap(), 2);
    assert!(workspace_snapshot(&path, &mut Vec::new()).is_err());
}

#[test]
fn snapshot_precision_check_only_rejects_out_of_range_text_integers() {
    for (token, valid) in [
        ("18446744073709551615", true),
        ("-9223372036854775808", true),
        ("-9223372036854775809", false),
        (r#"{"a":[18446744073709551616]}"#, false),
        (r#"{"18446744073709551616":"18446744073709551616"}"#, true),
        ("18446744073709551616.0", true),
        ("1e20", true),
    ] {
        let line = r#"{"schema":"grad.trajectory/1","group_id":"pair","role":"chosen",
            "metadata":{"id":18446744073709551617},
            "output":{"turns":[{"role":"assistant","content":[{"type":"text","text":TOKEN}]}]}}"#
            .replace("TOKEN", token);
        let row = serde_json::from_str(&line).unwrap();
        assert_eq!(check_dpo_snapshot(&line, &row, 1).is_ok(), valid, "{token}");
    }
}
