//! Worker transport for a standalone process. A worker credential is sent only
//! to the configured Grad server. Dataset segment URLs carry their own grants.
use super::{array, scoring::Scorers, text, worker, Result};
use crate::Problem;
use reqwest::{Client, Url};
use serde_json::{json, Value};
use std::{future::Future, time::Duration};
use tokio_util::sync::CancellationToken;

pub(super) struct Remote {
    http: Client,
    base: String,
    worker: String,
    settings: worker::Settings,
}

async fn credential() -> Option<String> {
    let value = if let Ok(token) = std::env::var("GRAD_WORKER_TOKEN") {
        token
    } else if let Some(path) = std::env::var_os("GRAD_WORKER_TOKEN_FILE") {
        tokio::fs::read_to_string(path).await.ok()?
    } else {
        std::env::var("TRAINER_API_KEY").ok()?
    };
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

impl Remote {
    async fn request(&self, path: &str, payload: Option<&Value>) -> Result<Value> {
        let url = format!("{}{path}", self.base);
        // A dropped response can follow a committed write. Leases and output keys
        // make these deliveries replayable, including the initial claim.
        for delay in [0, 100, 250, 500, 1000] {
            if delay != 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            let token = credential().await.ok_or_else(Problem::unavailable)?;
            let request = match payload {
                Some(body) => self.http.post(&url).json(body),
                None => self.http.get(&url),
            };
            let Ok(response) = request.bearer_auth(token).send().await else {
                continue;
            };
            let status = response.status();
            if status.is_server_error() || matches!(status.as_u16(), 408 | 429) {
                continue;
            }
            if !status.is_success() {
                return Err(Problem::unavailable());
            }
            match response.json().await {
                Ok(data) => return Ok(data),
                Err(e) if e.is_decode() => return Err(Problem::internal()),
                Err(_) => continue,
            }
        }
        Err(Problem::unavailable())
    }

    pub(super) async fn post(&self, job: &Value, action: &str, mut body: Value) -> Result<Value> {
        body["attempt"] = job["attempt"].clone();
        body["worker_id"] = json!(self.worker);
        let id = text(job, "id");
        self.request(&format!("/v1/trainer-jobs/{id}/{action}"), Some(&body))
            .await
    }

    pub(super) async fn records(&self, job: &Value) -> Result<Vec<Value>> {
        let path = text(&job["dataset"], "download_url");
        if !path.starts_with("/v1/trainer-jobs/") {
            return Err(Problem::invalid("Invalid dataset read plan URL."));
        }
        let plan = self.request(path, None).await?;
        if plan["format"] != "grad.dataset/2"
            || plan["version"] != job["dataset"]["version"]
            || !array(&plan["deltas"]).is_empty()
        {
            return Err(Problem::invalid(
                "Expected a complete materialized dataset snapshot.",
            ));
        }
        let mut records = Vec::new();
        for segment in array(&plan["base"]) {
            let address = text(segment, "url");
            let url = if address.starts_with('/') {
                format!("{}{address}", self.base)
            } else {
                address.to_owned()
            };
            let response = self
                .http
                .get(url)
                .send()
                .await
                .and_then(reqwest::Response::error_for_status)
                .map_err(|_| Problem::unavailable())?;
            let bytes = response.bytes().await.map_err(|_| Problem::unavailable())?;
            if segment["bytes"] != bytes.len() {
                return Err(Problem::invalid("Dataset segment size mismatch."));
            }
            records.extend(grad_store::decode_segment(bytes.to_vec()).await?);
        }
        if plan["record_count"] != records.len() {
            return Err(Problem::invalid("Dataset record count mismatch."));
        }
        Ok(records)
    }

    async fn execute(&self, job: &Value, stop: &CancellationToken) -> Result<()> {
        let spec = &job["eval"];
        let scorers = Scorers::new(array(&spec["rubric"]))?;
        let mut renewal = tokio::time::interval(self.settings.renew());
        let execution = worker::perform(
            worker::Delivery::Remote(self, job),
            spec,
            &scorers,
            self.settings.concurrency,
            stop,
        );
        tokio::pin!(execution);
        loop {
            tokio::select! {
                result=&mut execution=>return result,
                _=renewal.tick()=>{
                    if self.post(job,"heartbeat",json!({})).await?["should_stop"]==true{return Ok(());}
                }
            }
        }
    }

    async fn poll(&self, stop: &CancellationToken) -> Result<bool> {
        let request = json!({"worker_id":self.worker,"kinds":["eval"],"lease_seconds":self.settings.lease,"capabilities":["dataset_provider_snapshots"]});
        let response = self
            .request("/v1/trainer-jobs/claim", Some(&request))
            .await?;
        let job = &response["job"];
        if job.is_null() {
            return Ok(false);
        }
        if job["kind"] != "eval" || !job["eval"].is_object() {
            return Err(Problem::internal());
        }
        let final_state = match worker::attempt(stop, self.execute(job, stop)).await {
            None => json!({"status":"abandoned","reason":"compute_reclaimed"}),
            Some(Ok(())) => json!({"status":"completed"}),
            Some(Err(_)) => {
                json!({"status":"abandoned","reason":"worker_error","error":"Evaluation worker could not finish this attempt."})
            }
        };
        self.post(job, "complete", final_state).await?;
        Ok(true)
    }
}

pub async fn remote_worker(
    shutdown: impl Future<Output = ()>,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let base = std::env::var("GRAD_SERVER_URL")
        .map_err(|_| "Set GRAD_SERVER_URL to the Grad API origin.")?;
    let parsed = Url::parse(&base)?;
    if !matches!(parsed.scheme(), "http" | "https")
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err("Invalid GRAD_SERVER_URL.".into());
    }
    if credential().await.is_none() {
        return Err("Set GRAD_WORKER_TOKEN, GRAD_WORKER_TOKEN_FILE or TRAINER_API_KEY.".into());
    }
    let http = Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(120))
        .build()?;
    let worker = format!(
        "{}-{}",
        std::env::var("GRAD_WORKER_ID").unwrap_or_else(|_| "eval".into()),
        uuid::Uuid::new_v4().simple()
    );
    let remote = Remote {
        settings: worker::Settings::from_env()?,
        http,
        base: base.trim_end_matches('/').into(),
        worker,
    };
    let stop = CancellationToken::new();
    let run = async {
        while !stop.is_cancelled() {
            match remote.poll(&stop).await {
                Ok(true) => continue,
                Ok(false) => {}
                Err(_) => eprintln!("Evaluation worker could not complete its request."),
            }
            stop.run_until_cancelled(tokio::time::sleep(remote.settings.poll))
                .await;
        }
    };
    tokio::pin!(run);
    // Keep an outstanding claim alive so a lease committed just before
    // shutdown can be returned with its original attempt and worker ID.
    tokio::select! {
        biased;
        _ = shutdown => {
            stop.cancel();
            tokio::time::timeout(worker::DRAIN_LIMIT, run).await
                .map_err(|_| "Evaluation worker exceeded its shutdown deadline.")?;
        }
        _ = &mut run => {}
    }
    Ok(())
}
