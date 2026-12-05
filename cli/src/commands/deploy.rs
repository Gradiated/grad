//! `grad deploy`: publish an artifact on Gradiated Cloud as a version of a served model, wait
//! until serving has loaded and tested it, promote it, and print how to call it.
//!
//! The routes are the console's Deploy (see grad_sdk::deploy). Publishing is idempotent (the
//! same artifact returns its version and tests it again), so waiting re-publishes while the
//! check is `pending`, then promotes, retrying while no serving capacity could test it (503).

use std::time::{Duration, Instant};

use grad_sdk::{Artifact, ArtifactFormat, Client, DeploymentMode, Error as SdkError, ModelVersion};
use serde_json::{json, Map, Value};

use super::Ctx;
use crate::cli::DeployArgs;
use crate::output::{CliError, CliResult, EXIT_CONFLICT, EXIT_ERROR, EXIT_UNAVAILABLE};

/// Seconds between attempts while serving can't test the version yet. GRAD_DEPLOY_POLL_MS
/// shortens it (tests).
fn poll_interval() -> Duration {
    std::env::var("GRAD_DEPLOY_POLL_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(Duration::from_secs(10))
}

/// The artifact a reference names: `name@version` or `name@latest` (an artifact id), else a
/// run (id or name) and its released artifact, else an artifact name (its latest version).
async fn resolve(c: &Client, reference: &str) -> CliResult<Artifact> {
    if reference.contains('@') {
        return Ok(c.artifacts().get(reference).await?);
    }
    match c.runs().get(reference).await {
        Ok(run) => match run.artifact_id {
            Some(id) => Ok(c.artifacts().get(&id).await?),
            None => Err(CliError::new(
                EXIT_CONFLICT,
                "run_has_no_artifact",
                format!(
                    "Run '{}' has no artifact to deploy (status {}): a run releases one when it completes.",
                    reference,
                    run.status.as_str()
                ),
            )),
        },
        Err(SdkError::NotFound(_)) => Ok(c.artifacts().get(&format!("{}@latest", reference)).await?),
        Err(e) => Err(e.into()),
    }
}

fn rejected(version: &str, detail: Option<&str>) -> CliError {
    CliError::new(
        EXIT_CONFLICT,
        "deploy_rejected",
        format!(
            "Serving rejected version '{}'{}",
            version,
            detail.map(|d| format!(": {}", d)).unwrap_or_default()
        ),
    )
    .hint("Check that the artifact was trained with the current recipe (`grad artifacts get REF`), then retrain if needed.")
}

fn timed_out(reference: &str, secs: u64) -> CliError {
    CliError::new(
        EXIT_ERROR,
        "deploy_timeout",
        format!("No serving capacity could test the version within {}s.", secs),
    )
    .hint(format!(
        "Run `grad deploy {}` again: it returns the same version and tests it again (or pass --timeout).",
        reference
    ))
}

/// A SystemOne request body with the trained questions, for a decision model.
fn systemone_body(model_id: &str, artifact: &Artifact) -> Value {
    let mut questions = Map::new();
    if let Some(Value::Object(trained)) = artifact.manifest.get("questions") {
        for (name, q) in trained {
            let mut asked = Map::new();
            for key in ["type", "instructions", "criteria"] {
                if let Some(v) = q.get(key).filter(|v| !v.is_null()) {
                    asked.insert(key.into(), v.clone());
                }
            }
            questions.insert(name.clone(), Value::Object(asked));
        }
    }
    json!({ "model": model_id, "state": {"ticket": "Replace with the state to decide on."}, "questions": questions })
}

/// A SystemOne request body for a router: one `choice` question named `model` over the trained
/// candidates, as `router.select()` sends it in every SDK.
fn router_body(model_id: &str, artifact: &Artifact) -> Value {
    let candidates = artifact
        .manifest
        .get("candidates")
        .filter(|v| v.is_array())
        .cloned()
        .unwrap_or_else(|| json!(["CANDIDATE_A", "CANDIDATE_B"]));
    json!({
        "model": model_id,
        "state": [{"role": "user", "content": "Replace with the conversation to route."}],
        "questions": {"model": {"type": "choice", "criteria": candidates}},
    })
}

/// How to call the deployed model: curl and Python against the Cloud API.
fn call_snippets(base: &str, model_id: &str, artifact: &Artifact) -> (String, String) {
    let base = base.trim_end_matches('/');
    match artifact.format {
        ArtifactFormat::DecisionBundle => {
            let body = serde_json::to_string_pretty(&systemone_body(model_id, artifact)).unwrap_or_default();
            let curl = format!(
                "curl {base}/v1/systemone \\\n  -H \"Authorization: Bearer $GRADIATED_API_KEY\" \\\n  -H \"Content-Type: application/json\" \\\n  -d '{}'",
                body.replace('\'', "'\\''")
            );
            let python = format!(
                "import os, httpx\n\nbody = {}\nanswers = httpx.post(\n    \"{base}/v1/systemone\",\n    headers={{\"Authorization\": f\"Bearer {{os.environ['GRADIATED_API_KEY']}}\"}},\n    json=body,\n    timeout=60,\n).raise_for_status().json()[\"answers\"]\nprint(answers)",
                python_literal(&systemone_body(model_id, artifact), 0)
            );
            (curl, python)
        }
        ArtifactFormat::RouterBundle => {
            let body = serde_json::to_string_pretty(&router_body(model_id, artifact)).unwrap_or_default();
            let curl = format!(
                "curl {base}/v1/systemone \\\n  -H \"Authorization: Bearer $GRADIATED_API_KEY\" \\\n  -H \"Content-Type: application/json\" \\\n  -d '{}'",
                body.replace('\'', "'\\''")
            );
            let fallback = artifact
                .manifest
                .get("fallback_model")
                .and_then(Value::as_str)
                .unwrap_or("FALLBACK_MODEL");
            // Typed like the deployed-model handles (docs/production/python.md): pick.model is one
            // of the trained candidates, checked against the deployed router's.
            let candidates: Vec<String> = artifact
                .manifest
                .get("candidates")
                .and_then(Value::as_array)
                .map(|c| c.iter().filter_map(Value::as_str).map(|m| serde_json::to_string(m).unwrap_or_default()).collect())
                .unwrap_or_default();
            let (models, typed) = if candidates.is_empty() {
                (String::new(), String::new())
            } else {
                (
                    "from typing import Literal\n\n".to_string(),
                    format!("Models = Literal[{}]\n", candidates.join(", ")),
                )
            };
            let python = format!(
                "{models}from grad import Grad\n\n{typed}client = Grad()\nrouter = client.router({}{}, fallback={})\npick = router.select([{{\"role\": \"user\", \"content\": \"Replace with the conversation to route.\"}}])\nprint(pick.model, pick.confidence)",
                serde_json::to_string(model_id).unwrap_or_default(),
                if candidates.is_empty() { "" } else { ", candidates=Models" },
                serde_json::to_string(fallback).unwrap_or_default()
            );
            (curl, python)
        }
        _ => (
            format!(
                "curl {base}/v1/chat/completions \\\n  -H \"Authorization: Bearer $GRADIATED_API_KEY\" \\\n  -H \"Content-Type: application/json\" \\\n  -d '{{\"model\": \"{model_id}\", \"messages\": [{{\"role\": \"user\", \"content\": \"Hello\"}}]}}'"
            ),
            format!(
                "import os\nfrom openai import OpenAI\n\nclient = OpenAI(base_url=\"{base}/v1\", api_key=os.environ[\"GRADIATED_API_KEY\"])\nreply = client.chat.completions.create(model=\"{model_id}\", messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}])\nprint(reply.choices[0].message.content)"
            ),
        ),
    }
}

/// A JSON value as a Python literal (None/True/False), indented like `json.dumps(indent=4)`.
fn python_literal(v: &Value, depth: usize) -> String {
    let pad = "    ".repeat(depth + 1);
    let end = "    ".repeat(depth);
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_default(),
        Value::Array(items) if items.is_empty() => "[]".into(),
        Value::Array(items) => format!(
            "[\n{}\n{end}]",
            items
                .iter()
                .map(|i| format!("{pad}{},", python_literal(i, depth + 1)))
                .collect::<Vec<_>>()
                .join("\n")
        ),
        Value::Object(m) if m.is_empty() => "{}".into(),
        Value::Object(m) => format!(
            "{{\n{}\n{end}}}",
            m.iter()
                .map(|(k, i)| format!(
                    "{pad}{}: {},",
                    serde_json::to_string(k).unwrap_or_default(),
                    python_literal(i, depth + 1)
                ))
                .collect::<Vec<_>>()
                .join("\n")
        ),
    }
}

pub async fn deploy(ctx: &Ctx, a: DeployArgs) -> CliResult {
    let out = &ctx.out;
    let c = ctx.client().await?;
    let me = c.whoami().await?;
    if !matches!(me.deployment_mode, DeploymentMode::Cloud) {
        return Err(CliError::new(
            EXIT_UNAVAILABLE,
            "deploy_unavailable",
            format!(
                "grad deploy is Gradiated Cloud only: {} is a {} grad server, which trains models but doesn't serve them.",
                c.base_url(),
                me.deployment_mode.as_str()
            ),
        )
        .hint("Download the artifact (`grad artifacts download REF --output DIR`) and serve it yourself: docs/ARTIFACT_FORMATS.md has a reference loader for every format."));
    }

    let artifact = resolve(&c, &a.reference).await?;
    if artifact.format == ArtifactFormat::DecisionBundle
        && artifact.manifest.get("calibrated") == Some(&Value::Bool(false))
    {
        return Err(CliError::new(
            EXIT_CONFLICT,
            "artifact_uncalibrated",
            format!(
                "{} is uncalibrated (its manifest says calibrated: false): it was promoted from a checkpoint, whose heads have no fitted temperatures, or trained without a held-out selection fold. Gradiated Cloud doesn't serve uncalibrated decision models.",
                artifact.id
            ),
        )
        .hint("Deploy the run's final artifact (`grad deploy RUN`), or retrain with held-out data (split.eval_fraction > 0)."));
    }
    let model = a.model.clone().unwrap_or_else(|| artifact.name.clone());
    // A `grad login` session deploys through grad-server (its token is for grad only);
    // an API key calls the Cloud API's routes directly.
    let via_login = ctx.global.api_key.is_none() && ctx.login_token()?.is_some();
    let deployments = || {
        if via_login {
            c.deployments_via_grad_server()
        } else {
            c.deployments()
        }
    };
    let cred = deployments().credential().await?;
    let deadline = Instant::now() + Duration::from_secs(a.timeout);
    let wait = !a.no_wait;
    out.note(format!(
        "Publishing {} as a version of {}/{}",
        artifact.id, cred.organization_slug, model
    ));

    // Publish, again while serving couldn't test it yet: each publish tests the version.
    let (mut version, created) = loop {
        let p = deployments()
            .publish(
                &cred.workspace_id,
                &model,
                &artifact.id,
                a.version.as_deref(),
            )
            .await?;
        let q = p.version.qualification.clone().unwrap_or_default();
        match q.outcome.as_str() {
            "rejected" => return Err(rejected(&p.version.name, q.detail.as_deref())),
            "pending" if wait && Instant::now() < deadline => {
                out.note("Waiting for serving capacity to load and test it...");
                tokio::time::sleep(poll_interval()).await;
            }
            "pending" if wait => return Err(timed_out(&a.reference, a.timeout)),
            _ => break (p.version, p.created),
        }
    };
    let tested = version
        .qualification
        .as_ref()
        .map(|q| q.outcome.clone())
        .unwrap_or_default();

    let mut status = if tested == "passed" {
        "available"
    } else {
        "pending"
    };
    if !a.no_promote {
        loop {
            match deployments()
                .promote(&cred.workspace_id, &model, &version.id)
                .await
            {
                Ok(_) => {
                    version.is_production = true;
                    status = "production";
                    break;
                }
                Err(e) if e.status() == 409 => {
                    return Err(rejected(&version.name, Some(&e.to_string())))
                }
                Err(e) if e.status() == 503 && wait && Instant::now() < deadline => {
                    out.note("Waiting for serving capacity to test it before promoting...");
                    tokio::time::sleep(poll_interval()).await;
                }
                Err(e) if e.status() == 503 && wait => {
                    return Err(timed_out(&a.reference, a.timeout))
                }
                Err(e) if e.status() == 503 => {
                    status = "pending";
                    break;
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    let served = format!("{}/{}", cred.organization_slug, model);
    let pinned = format!("{}/{}", served, version.name);
    let call_as = if status == "production" {
        &served
    } else {
        &pinned
    };
    let (curl, python) = call_snippets(c.base_url(), call_as, &artifact);
    out.kv(&[
        ("model", served.clone()),
        (
            "version",
            format!(
                "{} ({})",
                version.name,
                if created { "new" } else { "already published" }
            ),
        ),
        ("artifact", artifact.id.clone()),
        ("status", status.to_string()),
    ]);
    match status {
        "production" => out.note(format!("✓ {} serves {} in production", served, version.name)),
        "available" => out.note(format!(
            "✓ Tested on serving; promote it with `grad deploy {}` (without --no-promote), or call it pinned as {}",
            a.reference, pinned
        )),
        _ => out.note(format!(
            "Serving hasn't tested it yet: run `grad deploy {}` again to wait for it.",
            a.reference
        )),
    }
    out.line("");
    out.line("Call it:");
    out.line("");
    out.line(&curl);
    out.line("");
    out.line(&python);
    out.done(&json!({
        "model": served,
        "pinned_model": pinned,
        "version": version_json(&version),
        "created": created,
        "status": status,
        "artifact": artifact.id,
        "call": { "model": call_as, "curl": curl, "python": python },
    }))
}

fn version_json(v: &ModelVersion) -> Value {
    serde_json::to_value(v).unwrap_or(Value::Null)
}
