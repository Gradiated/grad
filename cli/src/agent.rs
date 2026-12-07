use std::{
    io::{self, Read, Write},
    path::Path,
};

use clap::CommandFactory;
use grad_sdk::agent_tools::{catalog, Tool};
use serde_json::{json, Map, Value};

use crate::{
    cli::{Cli, ToolFormat, ToolsCmd},
    commands::Ctx,
    output::{self, CliError, CliResult, Out},
};

fn command_summary(command: &clap::Command) -> Value {
    json!({
        "name": command.get_name(),
        "aliases": command.get_visible_aliases().collect::<Vec<_>>(),
        "summary": command.get_about().map(ToString::to_string),
    })
}

pub fn commands(out: &Out, path: &[String]) -> CliResult {
    let mut root = Cli::command();
    root.build();
    let mut command = &root;
    for name in path {
        command = command
            .find_subcommand(name)
            .or_else(|| {
                command
                    .get_subcommands()
                    .find(|sub| sub.get_all_aliases().any(|a| a == name))
            })
            .filter(|sub| !sub.is_hide_set())
            .ok_or_else(|| {
                CliError::usage(format!("unknown command {name}"))
                    .hint("Run grad commands --json to list commands.")
            })?;
    }
    let mut command = command.clone().mut_args(|arg| arg.hide_env_values(true));
    if !out.json {
        output::stdout(format_args!("{}", command.render_long_help()));
        return Ok(());
    }

    let arguments: Vec<_> = command.get_arguments().filter(|arg| !arg.is_hide_set()).map(|arg| {
        json!({
            "name": arg.get_id().as_str(),
            "long": arg.get_long(),
            "short": arg.get_short(),
            "position": arg.get_index(),
            "help": arg.get_long_help().or_else(|| arg.get_help()).map(ToString::to_string),
            "required": arg.is_required_set(),
            "takes_value": arg.get_action().takes_values(),
            "num_values": arg.get_num_args().map(|n| json!({
                    "min": n.min_values(),
                    "max": (n.max_values() != usize::MAX).then(|| n.max_values()),
                })),
                "environment": arg.get_env().map(|name| name.to_string_lossy()),
            "value_names": arg.get_value_names().map(|names| names.iter().map(|n| n.as_str()).collect::<Vec<_>>()),
            "value_delimiter": arg.get_value_delimiter(),
            "default_values": arg.get_default_values().iter().map(|v| v.to_string_lossy()).collect::<Vec<_>>(),
            "choices": arg.get_possible_values().iter().filter(|v| !v.is_hide_set()).map(|v| v.get_name()).collect::<Vec<_>>(),
            "global": arg.is_global_set(),
        })
    }).collect();
    let subcommands: Vec<_> = command
        .get_subcommands()
        .filter(|sub| !sub.is_hide_set())
        .map(command_summary)
        .collect();
    out.done(&json!({
        "version": 1,
        "path": path,
        "command": command_summary(&command),
        "arguments": arguments,
        "subcommands": subcommands,
        "help": command.render_long_help().to_string(),
    }))
}

const GUIDES: &[(&str, &str, &str)] = &[
    (
        "agents",
        "Machine-readable commands, data and exit codes",
        include_str!("../docs/agents.md"),
    ),
    (
        "training",
        "Plan, start, monitor and diagnose training",
        include_str!("../docs/training.md"),
    ),
    (
        "datasets",
        "Inspect, import and export training data",
        include_str!("../docs/datasets.md"),
    ),
    (
        "evaluation",
        "Inspect model evaluations and failures",
        include_str!("../docs/evaluation.md"),
    ),
    (
        "auth",
        "Authenticate in a terminal or headless environment",
        include_str!("../docs/auth.md"),
    ),
];

pub fn docs(out: &Out, topic: Option<&str>) -> CliResult {
    if let Some(topic) = topic {
        let (_, title, contents) = GUIDES
            .iter()
            .find(|(name, _, _)| *name == topic)
            .ok_or_else(|| {
                CliError::usage(format!("unknown guide {topic}"))
                    .hint("Run grad docs to list guides.")
            })?;
        out.line(contents.trim_end());
        return out.done(&json!({"topic": topic, "title": title, "markdown": contents}));
    }
    out.table(
        &["guide", "subject"],
        GUIDES
            .iter()
            .map(|(name, title, _)| vec![format!("grad docs {name}"), (*title).into()])
            .collect(),
    );
    out.done(&json!(GUIDES
        .iter()
        .map(|(topic, title, _)| json!({"topic": topic, "title": title}))
        .collect::<Vec<_>>()))
}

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
            out.table(
                &["tool", "task", "cli"],
                catalog
                    .tools
                    .iter()
                    .map(|tool| {
                        vec![
                            tool.name.clone(),
                            tool.title.clone(),
                            tool.cli.clone().unwrap_or_default(),
                        ]
                    })
                    .collect(),
            );
            out.done(&json!({
                "version": catalog.version,
                "tools": catalog.tools.iter().map(|tool| json!({
                    "name": tool.name,
                    "title": tool.title,
                    "cli": tool.cli,
                    "annotations": tool.annotations,
                })).collect::<Vec<_>>(),
            }))
        }
        ToolsCmd::Describe { name } => {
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
                        .map(|key| cell(row_field(row, *key)))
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
                rows.iter().any(|row| {
                    row_field(row, *key).is_some_and(|v| !v.is_array() && !v.is_object())
                })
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
                            .map(|key| table_cell(&cell(row_field(row, *key))))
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
