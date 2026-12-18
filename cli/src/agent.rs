use std::{
    io::{self, Read, Write},
    path::Path,
};

use grad_sdk::agent_tools::{catalog, Tool};
use serde_json::{json, Map, Value};

use crate::{
    cli::{ToolFormat, ToolsCmd},
    commands::Ctx,
    output::{self, CliError, CliResult, Out},
};

fn tool(name: &str) -> CliResult<&'static Tool> {
    Tool::find(name).ok_or_else(|| {
        CliError::usage(format!("unknown tool {name}"))
            .hint("Run grad tools list --json to list tools.")
    })
}

fn read_input(path: Option<&Path>) -> CliResult<Map<String, Value>> {
    let Some(path) = path else {
        return Ok(Map::new());
    };
    let bytes = if path == Path::new("-") {
        let mut bytes = Vec::new();
        io::stdin().read_to_end(&mut bytes).map(|_| bytes)
    } else {
        std::fs::read(path)
    }
    .map_err(|error| {
        CliError::usage(format!(
            "could not read tool input {}: {error}",
            path.display()
        ))
    })?;
    serde_json::from_slice(&bytes)
        .map_err(|error| CliError::usage(format!("tool input must be a JSON object: {error}")))
}

pub async fn tools(ctx: &Ctx, action: ToolsCmd) -> CliResult {
    let out = &ctx.out;
    match action {
        ToolsCmd::List => {
            let catalog = catalog();
            let feedback_tool = crate::commands::feedback::tool_definition();
            let mut rows: Vec<Vec<String>> = catalog
                .tools
                .iter()
                .map(|tool| {
                    vec![
                        tool.name.clone(),
                        tool.title.clone(),
                        tool.cli.clone().unwrap_or_default(),
                    ]
                })
                .collect();
            rows.push(vec![
                feedback_tool["name"].as_str().unwrap_or_default().into(),
                feedback_tool["title"].as_str().unwrap_or_default().into(),
                feedback_tool["cli"].as_str().unwrap_or_default().into(),
            ]);
            out.table(&["tool", "task", "cli"], rows);
            let mut tools_json: Vec<Value> = catalog
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "name": tool.name,
                        "title": tool.title,
                        "cli": tool.cli,
                        "annotations": tool.annotations,
                    })
                })
                .collect();
            tools_json.push(json!({
                "name": feedback_tool["name"],
                "title": feedback_tool["title"],
                "cli": feedback_tool["cli"],
                "annotations": feedback_tool["annotations"],
            }));
            out.done(&json!({
                "version": catalog.version,
                "tools": tools_json,
            }))
        }
        ToolsCmd::Describe { name } => {
            if name == "grad_feedback" {
                let def = crate::commands::feedback::tool_definition();
                if out.json {
                    return out.done(&def);
                }
                out.line(serde_json::to_string_pretty(&def).expect("serializable tool"));
                return Ok(());
            }
            let tool = tool(&name)?;
            if out.json {
                return out.done(tool);
            }
            out.line(serde_json::to_string_pretty(tool).expect("serializable tool"));
            Ok(())
        }
        ToolsCmd::Call {
            name,
            input,
            format,
        } => {
            if name == "grad_feedback" {
                if !matches!(format, ToolFormat::Json) {
                    return Err(CliError::usage(
                        "grad_feedback tool only supports --format json",
                    ));
                }
                let input = read_input(input.as_deref())?;
                return crate::commands::feedback::call_as_tool(ctx, &input).await;
            }
            let tool = tool(&name)?;
            let input = read_input(input.as_deref())?;
            tool.validate(&input)?;
            let value = tool.call(&ctx.client().await?, &input).await?;
            if out.json {
                return out.done(&value);
            }
            display(out, &value, format)
        }
    }
}

fn display(out: &Out, value: &Value, format: ToolFormat) -> CliResult {
    let page = value.get("data").and_then(Value::as_array);
    let rows = page
        .or_else(|| value.as_array())
        .map(Vec::as_slice)
        .unwrap_or_else(|| std::slice::from_ref(value));
    let mut headers: Vec<&str> = rows
        .iter()
        .filter_map(Value::as_object)
        .flat_map(|row| row.keys().map(String::as_str))
        .collect();
    headers.sort_unstable();
    headers.dedup();
    if headers.is_empty() && !rows.is_empty() {
        headers.push("value");
    }
    for field in ["next_cursor", "tail_cursor"] {
        if let Some(cursor) = value
            .get(field)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            out.note(format!("{field}: {}", json!(cursor)));
        }
    }
    let cell = |value: Option<&Value>| match value {
        Some(Value::String(s)) => s.clone(),
        Some(value) => value.to_string(),
        None => String::new(),
    };
    match format {
        ToolFormat::Csv => {
            if headers.is_empty() {
                return Ok(());
            }
            let mut stdout = io::stdout().lock();
            let result = (|| {
                output::write_csv_row(&mut stdout, headers.iter().copied())?;
                for row in rows {
                    let cells: Vec<_> = headers
                        .iter()
                        .map(|key| cell(row_field(row, key)))
                        .collect();
                    output::write_csv_row(&mut stdout, cells.iter().map(String::as_str))?;
                }
                stdout.flush()
            })();
            match result {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
                Err(error) => Err(CliError::general("io_error", error.to_string())),
            }
        }
        ToolFormat::Table => {
            // Prefer scalar fields so tables scan easily. JSON and CSV keep nested detail.
            headers.retain(|key| {
                rows.iter()
                    .any(|row| row_field(row, key).is_some_and(|v| !v.is_array() && !v.is_object()))
            });
            if headers.is_empty() && !rows.is_empty() {
                out.line("(no scalar fields; use --json or --format csv)");
                return Ok(());
            }
            headers.sort_by_key(|key| match *key {
                "id" | "name" | "step" => 0,
                "status" | "type" | "loss" => 1,
                _ => 2,
            });
            headers.truncate(8);
            out.table(
                &headers,
                rows.iter()
                    .map(|row| {
                        headers
                            .iter()
                            .map(|key| table_cell(&cell(row_field(row, key))))
                            .collect()
                    })
                    .collect(),
            );
            Ok(())
        }
        ToolFormat::Json => out.done(value),
    }
}

fn row_field<'a>(row: &'a Value, key: &str) -> Option<&'a Value> {
    if row.is_object() {
        row.get(key)
    } else {
        Some(row)
    }
}

fn table_cell(text: &str) -> String {
    let mut chars = text.chars();
    let mut result = String::new();
    for c in chars.by_ref().take(60) {
        if c.is_control() {
            result.extend(c.escape_default());
        } else {
            result.push(c);
        }
    }
    if chars.next().is_some() {
        result.push('…');
    }
    result
}
