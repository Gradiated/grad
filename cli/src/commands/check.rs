//! `grad check`: compare your typing (a decision schema, or router candidates) with a deployed
//! version's contract, as the SDKs do on first use (docs/MODEL_CONTRACTS.md). For CI.

use std::io::Read;

use grad_sdk::{check_decision, check_router, schemas, ContractCheck};
use serde_json::{json, Value};

use super::Ctx;
use crate::cli::CheckArgs;
use crate::output::{CliError, CliResult, EXIT_CONFLICT};

fn read_schema(path: &str) -> CliResult<Value> {
    let raw = if path == "-" {
        let mut s = String::new();
        std::io::stdin()
            .read_to_string(&mut s)
            .map_err(|e| CliError::usage(format!("--schema -: {}", e)))?;
        s
    } else {
        std::fs::read_to_string(path)
            .map_err(|e| CliError::usage(format!("--schema {}: {}", path, e)))?
    };
    serde_json::from_str(&raw)
        .map_err(|e| CliError::usage(format!("--schema {}: not JSON Schema ({})", path, e)))
}

/// Candidates from --candidates (comma-separated) or a JSON Schema enum (`z.enum`, a Literal).
fn candidates(a: &CheckArgs, schema: Option<&Value>) -> CliResult<Option<Vec<String>>> {
    if let Some(list) = &a.candidates {
        return Ok(Some(
            list.split(',')
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty())
                .collect(),
        ));
    }
    let Some(schema) = schema else {
        return Ok(None);
    };
    let list = schema
        .get("enum")
        .and_then(Value::as_array)
        .map(|l| {
            l.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect::<Vec<_>>()
        })
        .ok_or_else(|| {
            CliError::usage(
                "--schema for a router must be an enum of model IDs (or pass --candidates a,b)",
            )
        })?;
    Ok(Some(list))
}

pub async fn check(ctx: &Ctx, a: CheckArgs) -> CliResult {
    let out = &ctx.out;
    let c = ctx.client().await?;
    let contract = c.model(&a.model)?.contract(false).await?;
    let schema = a.schema.as_deref().map(read_schema).transpose()?;
    let result: ContractCheck = match contract.kind.as_str() {
        "decision" => {
            let schema = schema.ok_or_else(|| CliError::usage(format!("{} is a decision model: pass its schema as JSON Schema with --schema FILE (Pydantic: Triage.model_json_schema(); Zod: z.toJSONSchema(Triage))", a.model)))?;
            let questions =
                schemas::inference_questions(&schema).map_err(|e| CliError::usage(e.message))?;
            check_decision(&questions, &contract)
        }
        "router" => check_router(candidates(&a, schema.as_ref())?.as_deref(), &contract, None),
        kind => {
            return Err(CliError::usage(format!(
                "{} is a {} model, which has no typing to check",
                a.model, kind
            )))
        }
    };
    for line in result.report().lines() {
        out.line(line);
    }
    let data = json!({
        "ok": result.ok(),
        "model": contract.model,
        "version": contract.version,
        "kind": contract.kind,
        "fingerprint": contract.fingerprint,
        "local_fingerprint": result.local_fingerprint,
        "errors": result.errors,
        "warnings": result.warnings,
        "contract": contract.to_json(),
    });
    if !result.ok() {
        let mut err = CliError::new(
            EXIT_CONFLICT,
            "contract_mismatch",
            format!(
                "{}@{} doesn't match your {} typing: {}",
                contract.model,
                contract.version,
                contract.kind,
                result.errors.join("; ")
            ),
        );
        err.data = Some(data);
        return Err(err);
    }
    out.done(&data)
}
