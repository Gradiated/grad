//! A file is staged only after selecting remote compute. The workspace
//! resolves it by content and the run pins version 1 even on a later retry.
use super::*;
use grad_sdk::TrainingInputRequest;
use std::path::Path;

pub(super) struct Snapshot {
    file: tempfile::NamedTempFile,
    digest: String,
    size: u64,
    pub count: u64,
    pub plan: Value,
}

// Do not change the submitted recipe. The server pins the original reference
// and enforces the budget against the exact adapter before scheduling.
pub(super) async fn estimate_request(
    c: &Client,
    req: &PlanRunRequest,
) -> CliResult<PlanRunRequest> {
    let mut estimate = req.clone();
    if let Some(reference) = req.recipe.model.as_deref().filter(|m| m.contains('@')) {
        estimate.recipe.model = Some(c.artifacts().get(reference).await?.base_model);
    }
    Ok(estimate)
}

impl Snapshot {
    pub fn prepare(req: &PlanRunRequest, path: &Path) -> CliResult<Self> {
        let file = tempfile::Builder::new().suffix(".jsonl").tempfile()?;
        let count = super::super::data::workspace_snapshot(
            path,
            &mut std::io::BufWriter::new(file.as_file()),
        )?;
        let size = file.as_file().metadata()?.len();
        let digest = grad_sdk::sha256_file(file.path())?;
        let mut request = json!(req);
        if let Some(fields) = request.as_object_mut() {
            fields.remove("project");
            fields.remove("dataset_snapshot");
        }
        // Only the server can bind integrations, evaluations or a versioned adapter.
        if let Some(fields) = request["recipe"].as_object_mut() {
            fields.remove("evals");
            fields.remove("loggers");
        }
        // Keep private paths out of the config and match direct planning.
        request["dataset"] = json!("local");
        let plan = grad_core::plan_sft_snapshot(&request, file.path(), None)
            .map_err(|e| CliError::usage(e.to_string()))?;
        Ok(Self {
            file,
            digest,
            size,
            count,
            plan,
        })
    }
    pub fn preview(
        &self,
        ctx: &Ctx,
        req: &PlanRunRequest,
        destination: &str,
        compute: &str,
        source_size: u64,
    ) -> CliResult {
        ctx.out.line(format!(
            "{} records · {} · destination {}",
            self.count,
            bytes(self.size as i64),
            sanitize_inline_text(destination)
        ));
        ctx.out.line(format!(
            "Catalog estimate {} · no upload or charge",
            usd(self.plan["estimated_cost_usd"].as_f64().unwrap_or_default())
        ));
        ctx.out.done(&json!({"compute":compute,"name":req.name,"records":self.count,
            "input":{"bytes":source_size,"transfer_bytes":self.size,"sha256":self.digest,"uploaded":false,"destination":destination},
            "estimated_cost_usd":self.plan["estimated_cost_usd"],"estimate_source":"catalog",
            "estimated_tokens":self.plan["estimated_tokens"],"estimated_steps":self.plan["estimated_steps"],
            "max_cost_usd":req.max_cost_usd,"requires_snapshot":true}))
    }
    pub async fn stage(
        &self,
        ctx: &Ctx,
        c: &Client,
        explicit: bool,
        cap: Option<f64>,
        private: bool,
    ) -> CliResult<(String, grad_sdk::DatasetSnapshot)> {
        let destination = sanitize_inline_text(c.base_url());
        let summary = if private {
            format!(
                "{} records · {} to {} for private training",
                self.count,
                bytes(self.size as i64),
                destination
            )
        } else {
            format!(
                "{} records · {} to {} · catalog estimate {} · limit {}",
                self.count,
                bytes(self.size as i64),
                destination,
                usd(self.plan["estimated_cost_usd"].as_f64().unwrap_or_default()),
                cap.map(usd).unwrap_or_else(|| "none".into())
            )
        };
        if !explicit {
            if ctx.global.is_non_interactive()
                || !std::io::stdin().is_terminal()
                || !std::io::stderr().is_terminal()
            {
                return Err(CliError::usage("Select --compute cloud and --max-cost-usd to authorize a file upload, or push a named dataset first."));
            }
            write!(
                std::io::stderr().lock(),
                "{summary}\nSave the file in this workspace and start training? [y/N] "
            )?;
            if !super::confirmed().await? {
                return Err(CliError::usage("Cancelled before file upload."));
            }
        } else {
            ctx.out.note(summary);
        }
        let mut request = TrainingInputRequest {
            sha256: self.digest.clone(),
            commit: false,
        };
        let datasets = c.datasets();
        let mut result = datasets.training_input(&request).await?;
        if result.upload_required {
            ctx.out
                .note(format!("Uploading {} validated bytes", self.size));
            let ticket = c.upload_file(self.file.path()).await?;
            if ticket.upload_id != self.digest {
                return Err(CliError::usage("Training input changed during upload."));
            }
            request.commit = true;
            result = datasets.training_input(&request).await?;
        } else {
            ctx.out.note("Reusing verified workspace input.");
        }
        let ds = result
            .dataset
            .ok_or_else(|| CliError::usage("No workspace snapshot returned."))?;
        if ds.version < 1 || ds.name != format!("input-{}", &self.digest[..48]) || ds.id.is_empty()
        {
            return Err(CliError::usage("Unexpected workspace snapshot."));
        }
        if ds.ready_version < 1 {
            let ready = datasets
                .wait_ready(&ds.name, 1, &WaitOptions::default())
                .await?;
            if ready.id != ds.id {
                return Err(CliError::usage("The workspace input was replaced."));
            }
        }
        Ok((
            ds.name,
            grad_sdk::DatasetSnapshot {
                id: ds.id,
                version: 1,
            },
        ))
    }
}
