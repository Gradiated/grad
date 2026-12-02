//! `grad integrations`: connections to providers; credentials are write-only.

use grad_sdk::{
    Client, CreateIntegration, Credentials, Error as SdkError, Integration, IntegrationUpdate,
    IntegrationUsage,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{IsTerminal, Read};

use super::{more_hint, page, Ctx};
use crate::cli::{CredentialArgs, IntegrationsCmd};
use crate::output::{when, CliError, CliResult, Out, EXIT_CONFLICT};

/// Credentials are small; the server caps each value at 8 KiB.
const MAX_STDIN_BYTES: u64 = 64 * 1024;

/// One credential field of a provider.
struct Field {
    /// Wire name (`public_key`).
    wire: &'static str,
    /// Prompt label (`Langfuse public key`).
    label: &'static str,
    required: bool,
    /// The provider SDK's own environment variable.
    env: &'static str,
}

struct Provider {
    name: &'static str,
    fields: &'static [Field],
    /// Environment variables that hold the host, first set wins.
    host_env: &'static [&'static str],
    host_required: bool,
}

const fn field(
    wire: &'static str,
    label: &'static str,
    required: bool,
    env: &'static str,
) -> Field {
    Field {
        wire,
        label,
        required,
        env,
    }
}

const PROVIDERS: &[Provider] = &[
    Provider {
        name: "langfuse",
        fields: &[
            field(
                "public_key",
                "Langfuse public key",
                true,
                "LANGFUSE_PUBLIC_KEY",
            ),
            field(
                "secret_key",
                "Langfuse secret key",
                true,
                "LANGFUSE_SECRET_KEY",
            ),
        ],
        host_env: &["LANGFUSE_HOST", "LANGFUSE_BASE_URL"],
        host_required: false,
    },
    Provider {
        name: "langsmith",
        fields: &[field(
            "api_key",
            "LangSmith API key",
            true,
            "LANGSMITH_API_KEY",
        )],
        host_env: &["LANGSMITH_ENDPOINT"],
        host_required: false,
    },
    Provider {
        name: "braintrust",
        fields: &[field(
            "api_key",
            "Braintrust API key",
            true,
            "BRAINTRUST_API_KEY",
        )],
        host_env: &[],
        host_required: false,
    },
    Provider {
        name: "posthog",
        fields: &[field(
            "personal_api_key",
            "PostHog personal API key",
            true,
            "POSTHOG_PERSONAL_API_KEY",
        )],
        host_env: &["POSTHOG_HOST"],
        host_required: false,
    },
    Provider {
        name: "phoenix",
        fields: &[field(
            "api_key",
            "Phoenix API key",
            false,
            "PHOENIX_API_KEY",
        )],
        host_env: &[],
        host_required: true,
    },
    Provider {
        name: "huggingface",
        fields: &[field("token", "Hugging Face token", true, "HF_TOKEN")],
        host_env: &[],
        host_required: false,
    },
    Provider {
        name: "wandb",
        fields: &[field("api_key", "W&B API key", true, "WANDB_API_KEY")],
        host_env: &["WANDB_BASE_URL"],
        host_required: false,
    },
    Provider {
        name: "mlflow",
        fields: &[field(
            "token",
            "MLflow tracking token",
            false,
            "MLFLOW_TRACKING_TOKEN",
        )],
        host_env: &["MLFLOW_TRACKING_URI"],
        host_required: true,
    },
];

fn provider(name: &str) -> CliResult<&'static Provider> {
    let name = name.trim().to_ascii_lowercase();
    let name = match name.as_str() {
        "hf" | "hugging-face" => "huggingface",
        "weights-and-biases" | "wb" => "wandb",
        other => other,
    };
    PROVIDERS.iter().find(|p| p.name == name).ok_or_else(|| {
        CliError::usage(format!(
            "unknown provider '{}': use one of {}",
            name,
            PROVIDERS
                .iter()
                .map(|p| p.name)
                .collect::<Vec<_>>()
                .join(", ")
        ))
    })
}

/// Credential fields by wire name.
type Creds = BTreeMap<String, String>;

/// The SDK's typed credentials (fields are checked against the provider before).
fn to_sdk(creds: &Creds) -> CliResult<Credentials> {
    let mut out = Credentials::default();
    for (k, v) in creds {
        let slot = match k.as_str() {
            "public_key" => &mut out.public_key,
            "secret_key" => &mut out.secret_key,
            "api_key" => &mut out.api_key,
            "personal_api_key" => &mut out.personal_api_key,
            "token" => &mut out.token,
            other => {
                return Err(CliError::usage(format!(
                    "--credentials-stdin: unknown credential field '{}' (fields: public_key, secret_key, api_key, personal_api_key, token)",
                    other
                )))
            }
        };
        *slot = Some(v.clone());
    }
    Ok(out)
}

fn env_var(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// The provider's own environment variables. `all_required`: every required
/// field must be set (add); otherwise any set subset (update).
fn from_env(p: &Provider, all_required: bool) -> CliResult<Creds> {
    let mut creds = Creds::new();
    let mut missing = Vec::new();
    for f in p.fields {
        match env_var(f.env) {
            Some(v) => {
                creds.insert(f.wire.into(), v);
            }
            None if f.required && all_required => missing.push(f.env),
            None => {}
        }
    }
    if !missing.is_empty() {
        return Err(CliError::usage(format!(
            "--from-env: {} {} not set",
            missing.join(" and "),
            if missing.len() == 1 { "is" } else { "are" }
        )));
    }
    if creds.is_empty() && !all_required && !p.fields.is_empty() {
        return Err(CliError::usage(format!(
            "--from-env: none of {} is set",
            p.fields
                .iter()
                .map(|f| f.env)
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    Ok(creds)
}

fn host_from_env(p: &Provider) -> Option<String> {
    p.host_env.iter().find_map(|k| env_var(k))
}

/// Raw credentials text from stdin.
fn read_stdin() -> CliResult<String> {
    let mut raw = String::new();
    std::io::stdin()
        .lock()
        .take(MAX_STDIN_BYTES + 1)
        .read_to_string(&mut raw)
        .map_err(|e| CliError::general("io_error", format!("could not read stdin: {}", e)))?;
    if raw.len() as u64 > MAX_STDIN_BYTES {
        return Err(CliError::usage(
            "credentials on stdin are limited to 64 KiB",
        ));
    }
    let text = raw.trim();
    if text.is_empty() {
        return Err(CliError::usage(
            "--credentials-stdin: nothing on stdin (pipe a JSON object of credential fields)",
        ));
    }
    Ok(text.to_string())
}

/// A JSON object of wire fields (checked against the provider's fields when known).
fn parse_json_creds(text: &str, p: Option<&Provider>) -> CliResult<Creds> {
    let obj: serde_json::Map<String, Value> = serde_json::from_str(text)
        .map_err(|e| CliError::usage(format!("--credentials-stdin: not a JSON object: {}", e)))?;
    let mut creds = Creds::new();
    for (k, v) in obj {
        let v = v.as_str().ok_or_else(|| {
            CliError::usage(format!("--credentials-stdin: '{}' must be a string", k))
        })?;
        if let Some(p) = p.filter(|p| !p.fields.iter().any(|f| f.wire == k)) {
            return Err(CliError::usage(format!(
                "--credentials-stdin: {} takes {}, not '{}'",
                p.name,
                p.fields
                    .iter()
                    .map(|f| f.wire)
                    .collect::<Vec<_>>()
                    .join(", "),
                k
            )));
        }
        creds.insert(k, v.to_string());
    }
    Ok(creds)
}

/// stdin text: a JSON object of wire fields, or the bare key for a one-field provider.
fn parse_stdin(text: &str, p: &Provider) -> CliResult<Creds> {
    if text.starts_with('{') {
        return parse_json_creds(text, Some(p));
    }
    match p.fields {
        [only] => Ok(Creds::from([(only.wire.to_string(), text.to_string())])),
        _ => Err(CliError::usage(format!(
            "--credentials-stdin: {} has several credentials; pipe a JSON object such as {}",
            p.name,
            json!(p
                .fields
                .iter()
                .map(|f| (f.wire, "..."))
                .collect::<BTreeMap<_, _>>())
        ))),
    }
}

/// Hidden prompts, one per field. `keep`: empty input keeps the current value
/// (update); otherwise required fields must be entered (add).
fn prompt(p: &Provider, keep: bool) -> CliResult<Creds> {
    let mut creds = Creds::new();
    for f in p.fields {
        let suffix = if keep {
            " (empty keeps it)"
        } else if !f.required {
            " (optional)"
        } else {
            ""
        };
        loop {
            let v =
                rpassword::prompt_password(format!("{}{}: ", f.label, suffix)).map_err(|e| {
                    CliError::general("io_error", format!("could not read the credential: {}", e))
                })?;
            let v = v.trim().to_string();
            if !v.is_empty() {
                creds.insert(f.wire.into(), v);
                break;
            }
            if keep || !f.required {
                break;
            }
            eprintln!("{} is required.", f.label);
        }
    }
    Ok(creds)
}

/// Credentials from the chosen source, or None when none was chosen and there is no terminal.
fn read_credentials(p: &Provider, args: &CredentialArgs, keep: bool) -> CliResult<Option<Creds>> {
    if args.from_env {
        return from_env(p, !keep).map(Some);
    }
    if args.credentials_stdin {
        return parse_stdin(&read_stdin()?, p).map(Some);
    }
    if std::io::stdin().is_terminal() {
        return prompt(p, keep).map(Some);
    }
    // Without a terminal, a provider whose credentials are all optional needs none.
    if !keep && p.fields.iter().all(|f| !f.required) {
        return Ok(Some(Creds::new()));
    }
    Ok(None)
}

fn status_line(i: &Integration) -> String {
    match (i.status.as_str(), &i.last_error) {
        ("failing", Some(e)) => format!("failing: {}", e),
        (s, _) => s.to_string(),
    }
}

fn used_by(i: &Integration) -> String {
    describe_usage(&i.used_by)
}

fn describe_usage(u: &IntegrationUsage) -> String {
    if u.count == 0 {
        return "-".into();
    }
    let mut parts = Vec::new();
    if !u.sources.is_empty() {
        parts.push(format!(
            "sources {}",
            u.sources
                .iter()
                .map(|s| format!("{} ({})", s.id, s.dataset))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if !u.imports.is_empty() {
        parts.push(format!(
            "imports {}",
            u.imports
                .iter()
                .map(|s| s.id.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if !u.runs.is_empty() {
        parts.push(format!(
            "runs {}",
            u.runs
                .iter()
                .map(|r| format!("{} ({})", r.name, r.id))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let listed = u.sources.len() + u.imports.len() + u.runs.len();
    if (u.count as usize) > listed {
        parts.push(format!("{} more", u.count as usize - listed));
    }
    parts.join("; ")
}

fn print_test(out: &Out, i: &Integration) {
    match i.status.as_str() {
        "active" => out.line(format!("✓ Connection test passed ({})", i.host)),
        _ => out.warn(format!(
            "connection test failed for {}: {} (fix it with `grad integrations update {}`)",
            i.name,
            i.last_error.as_deref().unwrap_or("no detail"),
            i.name
        )),
    }
}

/// Tests right after `add`: a failure is reported, the integration stays.
async fn test_after_add(out: &Out, c: &Client, created: Integration) -> Integration {
    match c.integrations().test(&created.name).await {
        Ok(tested) => {
            print_test(out, &tested);
            tested
        }
        Err(e) => {
            out.warn(format!(
                "could not test {}: {} (retry with `grad integrations test {}`)",
                created.name,
                CliError::from(e).message,
                created.name
            ));
            created
        }
    }
}

pub async fn integrations(ctx: &Ctx, action: IntegrationsCmd) -> CliResult {
    let out = &ctx.out;
    match action {
        IntegrationsCmd::Add {
            provider: kind,
            name,
            host,
            credentials,
        } => {
            let p = provider(&kind)?;
            let host = host.or_else(|| credentials.from_env.then(|| host_from_env(p)).flatten());
            if p.host_required && host.is_none() {
                let env = p
                    .host_env
                    .first()
                    .map(|e| format!(" (or {} with --from-env)", e))
                    .unwrap_or_default();
                return Err(CliError::usage(format!("{} needs --host{}", p.name, env)));
            }
            let creds = read_credentials(p, &credentials, false)?.ok_or_else(|| {
                CliError::usage(format!(
                    "no credentials: run in a terminal to be prompted, or pass --from-env ({}) or --credentials-stdin",
                    p.fields.iter().map(|f| f.env).collect::<Vec<_>>().join(", ")
                ))
            })?;
            let missing: Vec<&str> = p
                .fields
                .iter()
                .filter(|f| f.required && !creds.contains_key(f.wire))
                .map(|f| f.wire)
                .collect();
            if !missing.is_empty() {
                return Err(CliError::usage(format!(
                    "{} needs {}",
                    p.name,
                    missing.join(" and ")
                )));
            }
            let c = ctx.client().await?;
            let req = CreateIntegration {
                provider: p.name.to_string(),
                name,
                host,
                credentials: if creds.is_empty() {
                    None
                } else {
                    Some(to_sdk(&creds)?)
                },
            };
            let created = c.integrations().create(&req).await?;
            out.line(format!(
                "✓ Connected {} as {} ({})",
                p.name, created.name, created.host
            ));
            let tested = test_after_add(out, &c, created).await;
            match p.name {
                "huggingface" => out.line(format!(
                    "  Import gated datasets with: grad datasets import hf ORG/NAME --integration {}",
                    tested.name
                )),
                "wandb" | "mlflow" => out.line(format!(
                    "  Log runs with: loggers: [{{kind: {}, integration: {}}}] in a run file",
                    p.name, tested.name
                )),
                _ => out.line(format!(
                    "  Sync a dataset with: grad sources add DATASET --from {}",
                    tested.name
                )),
            }
            out.done(&tested)
        }
        IntegrationsCmd::List {
            provider: kind,
            page: pg,
        } => {
            let kind = kind.map(|k| provider(&k).map(|p| p.name)).transpose()?;
            let c = ctx.client().await?;
            let res = c.integrations().list(kind, &page(&pg)).await?;
            out.table(
                &["name", "provider", "host", "status", "used by", "checked"],
                res.data
                    .iter()
                    .map(|i| {
                        vec![
                            i.name.clone(),
                            i.provider.clone(),
                            i.host.clone(),
                            i.status.clone(),
                            if i.used_by.count == 0 {
                                "-".into()
                            } else {
                                i.used_by.count.to_string()
                            },
                            i.last_checked_at
                                .as_deref()
                                .map(when)
                                .unwrap_or_else(|| "-".into()),
                        ]
                    })
                    .collect(),
            );
            for i in res.data.iter().filter(|i| i.status == "failing") {
                out.line(format!(
                    "! {} is failing: {}",
                    i.name,
                    i.last_error.as_deref().unwrap_or("connection test failed")
                ));
            }
            more_hint(
                out,
                "/v1/integrations",
                &pg,
                res.data.len(),
                res.next_cursor.as_deref(),
            )?;
            out.done(&res)
        }
        IntegrationsCmd::Get { name } => {
            let c = ctx.client().await?;
            let i = c.integrations().get(&name).await?;
            out.kv(&[
                ("name", i.name.clone()),
                ("provider", i.provider.clone()),
                ("host", i.host.clone()),
                ("status", status_line(&i)),
                (
                    "checked",
                    i.last_checked_at
                        .as_deref()
                        .map(when)
                        .unwrap_or_else(|| "never".into()),
                ),
                ("used by", used_by(&i)),
                ("created", when(&i.created_at)),
                ("updated", when(&i.updated_at)),
            ]);
            out.done(&i)
        }
        IntegrationsCmd::Test { name } => {
            let c = ctx.client().await?;
            let i = c.integrations().test(&name).await?;
            if i.status == "active" {
                out.line(format!("✓ {}: connection test passed ({})", i.name, i.host));
                return out.done(&i);
            }
            let detail = i.last_error.clone().unwrap_or_else(|| "no detail".into());
            let mut err = CliError::general(
                "integration_failing",
                format!("{}: connection test failed: {}", i.name, detail),
            )
            .hint(format!(
                "Fix the credentials or host with `grad integrations update {}`.",
                i.name
            ));
            err.data = serde_json::to_value(&i).ok();
            Err(err)
        }
        IntegrationsCmd::Update {
            name,
            host,
            credentials,
        } => {
            let c = ctx.client().await?;
            let stdin = if credentials.credentials_stdin {
                Some(read_stdin()?)
            } else {
                None
            };
            let creds = if let Some(text) = stdin.as_deref().filter(|t| t.starts_with('{')) {
                // A JSON object names its fields: the server checks them.
                parse_json_creds(text, None)?
            } else if credentials.from_env || stdin.is_some() || host.is_none() {
                let current = c.integrations().get(&name).await?;
                let p = provider(&current.provider)?;
                if let Some(text) = stdin.as_deref() {
                    parse_stdin(text, p)?
                } else {
                    read_credentials(p, &credentials, true)?.ok_or_else(|| {
                    CliError::usage(
                        "nothing to change: pass --host, --from-env or --credentials-stdin (or run in a terminal to be prompted)",
                    )
                })?
                }
            } else {
                Creds::new()
            };
            if host.is_none() && creds.is_empty() {
                return Err(CliError::usage(
                    "nothing to change: no credential was entered and no --host given",
                ));
            }
            let rotates = !creds.is_empty();
            let change = IntegrationUpdate {
                host: host.map(Some),
                credentials: if rotates { Some(to_sdk(&creds)?) } else { None },
            };
            let i = c.integrations().update(&name, &change).await?;
            out.line(format!(
                "✓ Updated {}{}",
                i.name,
                if rotates {
                    "; its paused sources resume"
                } else {
                    ""
                }
            ));
            out.line(format!("  Test it with: grad integrations test {}", i.name));
            out.done(&i)
        }
        IntegrationsCmd::Rm { name } => {
            let c = ctx.client().await?;
            match c.integrations().delete(&name).await {
                Ok(()) => {
                    out.line(format!("✓ Deleted integration {}", name));
                    out.done(&json!({ "name": name, "deleted": true }))
                }
                Err(e @ SdkError::Conflict(_)) if e.code() == "integration_in_use" => {
                    // What to remove first: the problem's used_by, else the integration's own.
                    let usage = match e.used_by() {
                        Some(u) => Some(u),
                        None => c.integrations().get(&name).await.ok().map(|i| i.used_by),
                    };
                    let mut err = CliError::from(e);
                    err.exit = EXIT_CONFLICT;
                    if let Some(u) = usage {
                        out.note(format!("{} is used by: {}", name, describe_usage(&u)));
                        err.data = Some(json!({ "used_by": u }));
                    }
                    Err(err.hint(
                        "Remove the sources that use it (`grad sources rm ID`), or wait for its imports and runs to finish.",
                    ))
                }
                Err(e) => Err(e.into()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn providers_resolve_with_aliases() {
        assert_eq!(provider("HF").unwrap().name, "huggingface");
        assert_eq!(provider(" Langfuse ").unwrap().name, "langfuse");
        assert!(provider("datadog").is_err());
    }

    #[test]
    fn every_provider_has_its_fields() {
        let fields = |n: &str| {
            provider(n)
                .unwrap()
                .fields
                .iter()
                .map(|f| (f.wire, f.required))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            fields("langfuse"),
            [("public_key", true), ("secret_key", true)]
        );
        assert_eq!(fields("posthog"), [("personal_api_key", true)]);
        assert_eq!(fields("phoenix"), [("api_key", false)]);
        assert_eq!(fields("mlflow"), [("token", false)]);
        assert!(provider("phoenix").unwrap().host_required);
        assert!(provider("mlflow").unwrap().host_required);
    }
}
