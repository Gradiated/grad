//! Workspace-scoped, immutable environment bundles. Inspect tar entries in memory
//! without extracting, following links or displaying tests or reference solutions.
use crate::{blobs::hash, new_id, page::Filter, workspace_key, RunQuery, Store, StoreError};
use flate2::read::GzDecoder;
use serde_json::{json, Value};
use std::{collections::BTreeMap, io::Read, path::Component};

const ENV:&str="SELECT to_jsonb(j)-'bundle_key'-'deleted_at',bundle_key FROM grad_environments j WHERE deleted_at IS NULL";
const COMPOSE: [&str; 4] = [
    "docker-compose.yaml",
    "docker-compose.yml",
    "compose.yaml",
    "compose.yml",
];
type Result<T> = std::result::Result<T, StoreError>;
type Files = BTreeMap<String, String>;

fn entries(data: &[u8]) -> Result<Files> {
    let mut files = Files::new();
    let mut archive = tar::Archive::new(GzDecoder::new(data).take(256 * 1024 * 1024 + 1));
    let mut total = 0u64;
    for (i, item) in archive.entries()?.enumerate() {
        let mut item = item?;
        let path = item.path()?;
        let kind = item.header().entry_type();
        if i >= 10000
            || path
                .components()
                .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return Err(StoreError::InvalidRecord);
        }
        if kind.is_dir() {
            continue;
        }
        let path = path
            .to_str()
            .ok_or(StoreError::InvalidRecord)?
            .trim_start_matches("./")
            .to_owned();
        total = total.saturating_add(item.size());
        if total > 256 * 1024 * 1024
            || !kind.is_file()
            || path.is_empty()
            || path.contains('\\')
            || files.contains_key(&path)
        {
            return Err(StoreError::InvalidRecord);
        }
        if path.split('/').any(|p| matches!(p, "tests" | "solution")) {
            continue;
        }
        let mut text = String::new();
        if matches!(
            path.rsplit('/').next(),
            Some("task.toml" | "instruction.md" | "README.md")
        ) {
            item.read_to_string(&mut text)?;
        }
        files.insert(path, text);
    }
    if let Some((folder, _)) = files.keys().next().and_then(|k| k.split_once('/')) {
        let prefix = format!("{folder}/");
        if files.keys().all(|k| k.starts_with(&prefix)) {
            files = files
                .into_iter()
                .map(|(key, value)| (key[prefix.len()..].to_string(), value))
                .collect();
        }
    }
    Ok(files)
}

fn quantity(values: &[&Value], fallback: f64) -> f64 {
    values
        .iter()
        .find_map(|v| v.as_f64().filter(|x| *x > 0.))
        .unwrap_or(fallback)
}

fn inspect(
    name: &str,
    requested: Option<&str>,
    defaults: &Value,
    files: &Files,
) -> Result<(String, Value, bool)> {
    let mut prefixes = files
        .keys()
        .filter_map(|path| path.strip_suffix("task.toml"))
        .filter(|prefix| {
            (prefix.is_empty() || prefix.ends_with('/'))
                && prefix.matches('/').count() <= 3
                && files.contains_key(&format!("{prefix}instruction.md"))
        })
        .collect::<Vec<_>>();
    if prefixes.contains(&"") {
        prefixes = vec![""];
    }
    let harbor = !prefixes.is_empty() && requested != Some("sandbox");
    let compose = |prefix: &str| {
        COMPOSE
            .iter()
            .any(|f| files.contains_key(&format!("{prefix}{f}")))
    };
    if !harbor {
        if requested == Some("harbor")
            || !(compose("")
                || compose("environment/")
                || files.contains_key("Dockerfile")
                || files.contains_key("environment/Dockerfile"))
        {
            return Err(StoreError::InvalidRecord);
        }
        prefixes = vec![""];
    }
    let mut tasks = Vec::new();
    let mut any_compose = false;
    for prefix in prefixes {
        let cfg = if harbor {
            let toml: toml::Value = toml::from_str(&files[&format!("{prefix}task.toml")])
                .map_err(|_| StoreError::InvalidRecord)?;
            serde_json::to_value(toml).map_err(|_| StoreError::InvalidRecord)?
        } else {
            json!({})
        };
        let agent = &cfg["agent"];
        let env = &cfg["environment"];
        let task = cfg["metadata"]["name"]
            .as_str()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| {
                prefix
                    .trim_end_matches('/')
                    .rsplit('/')
                    .next()
                    .filter(|v| !v.is_empty())
            })
            .unwrap_or(name);
        let text = files
            .get(&format!("{prefix}instruction.md"))
            .or_else(|| files.get("README.md"))
            .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
            .unwrap_or_else(|| format!("Complete the task in sandbox '{name}'."));
        let compose = compose(&format!("{prefix}environment/")) || (!harbor && compose(""));
        any_compose |= compose;
        tasks.push(json!({"name":task,"instruction_summary":text.chars().take(240).collect::<String>(),
            "timeout_s":quantity(&[&agent["timeout_sec"],&agent["timeout_s"],&defaults["timeout_s"]],600.),
            "cpus":quantity(&[&env["cpus"],&env["cpu"],&defaults["cpus"],&defaults["cpu"]],2.),
            "memory_mb":quantity(&[&env["memory_mb"],&env["memory"],&defaults["memory_mb"]],2048.) as u64,
            "requires_compose":compose}));
    }
    Ok((
        if harbor { "harbor" } else { "sandbox" }.to_owned(),
        json!(tasks),
        any_compose,
    ))
}

impl Store {
    pub async fn create_environment(
        &self,
        ws: &str,
        name: &str,
        version: Option<&str>,
        format: Option<&str>,
        defaults: Value,
        data: Vec<u8>,
    ) -> Result<Value> {
        let id = new_id("env");
        let key = format!("ws/{}/environments/{id}/bundle.tar.gz", workspace_key(ws));
        let (files, digest, data) = tokio::task::spawn_blocking(move || {
            let files = entries(&data).map_err(|_| StoreError::InvalidRecord)?;
            Ok::<_, StoreError>((files, hash(&data), data))
        })
        .await
        .map_err(|_| StoreError::InvalidRecord)??;
        let (format, tasks, compose) = inspect(name, format, &defaults, &files)?;
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        tx.query_one(
            "SELECT pg_advisory_xact_lock(hashtextextended($1,0))",
            &[&format!("env:{ws}:{name}")],
        )
        .await?;
        let version=match version{
            Some(v)=>v.to_string(),
            None=>tx.query_one("SELECT 'v'||(coalesce(max(substring(version FROM 2)::numeric),0)+1)::text FROM grad_environments
                WHERE workspace_id=$1 AND name=$2 AND deleted_at IS NULL AND version ~ '^v[0-9]+$'",&[&ws,&name]).await?.try_get(0)?,
        };
        let row=tx.query_opt("INSERT INTO grad_environments AS e(id,workspace_id,name,version,format,bundle_key,bundle_sha256,bundle_bytes,
             task_count,tasks_meta,default_spec,requires_compose) VALUES($1,$2,$3,$4,$5,$6,$7,$8,jsonb_array_length($9),$9,$10,$11)
             ON CONFLICT DO NOTHING RETURNING to_jsonb(e)-'bundle_key'-'deleted_at'",
             &[&id,&ws,&name,&version,&format,&key,&digest,&(data.len() as i64),&tasks,&defaults,&compose]).await?.ok_or(StoreError::Conflict)?;
        self.objects()?.put(&key, data).await?;
        tx.commit().await?;
        Ok(row.try_get(0)?)
    }
    pub async fn environment(&self, ws: &str, reference: &str) -> Result<Option<(Value, String)>> {
        let (name, version) = reference.rsplit_once('@').unwrap_or((reference, "latest"));
        self.client().await?.query_opt(&format!("{ENV} AND workspace_id=$1 AND (id=$2 OR (name=$3 AND ($4='latest' OR version=$4)))
            ORDER BY (id=$2) DESC,created_at DESC,id DESC LIMIT 1"),&[&ws,&reference,&name,&version]).await?
            .map(|row|Ok((row.try_get(0)?,row.try_get(1)?))).transpose()
    }
    pub async fn environments(&self, ws: &str, q: &RunQuery, name: Option<&str>) -> Result<Value> {
        self.page(ws, q, ENV, Filter::Name(name)).await
    }
    pub async fn delete_environment(&self, ws: &str, id: &str) -> Result<bool> {
        Ok(self.client().await?.execute("UPDATE grad_environments SET deleted_at=now() WHERE workspace_id=$1 AND id=$2 AND deleted_at IS NULL",&[&ws,&id]).await?==1)
    }
}
