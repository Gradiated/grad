//! Worker transport for a standalone process. A worker credential is sent only
//! to the configured Grad server. Dataset segment URLs carry their own grants.
use super::{array, scoring::Scorers, text, worker, Result};
use crate::Problem;
use futures_util::{stream::BoxStream, StreamExt};
use grad_store::{FoldOverlay, Store, StoreError};
use reqwest::{Client, Url};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::{future::Future, time::Duration};
use tokio_util::sync::CancellationToken;

type Records<'a> = BoxStream<'a, Result<Value>>;

#[derive(Default)]
struct Bucket {
    base: Vec<Value>,
    delta: Option<Value>,
}

/// The task index used to resume a partial eval depends on this order:
/// bucket, unreplaced base rows in file order, then delta content in file order.
/// Load a bucket's delta once and only one base file at a time.
fn plan_records<'a, F, Fut>(mut plan: Value, load: F) -> Result<Records<'a>>
where
    F: Fn(Value) -> Fut + Send + 'a,
    Fut: Future<Output = Result<Vec<Value>>> + Send + 'a,
{
    let invalid = || Problem::invalid("Invalid dataset read plan.");
    if plan["format"] != "grad.dataset/2" {
        return Err(invalid());
    }
    let bits = plan["bucket_bits"]
        .as_u64()
        .filter(|n| *n <= 12)
        .ok_or_else(invalid)?;
    let count = plan["record_count"].as_u64().ok_or_else(invalid)?;
    // Base plus delta counts are provisional until the next major fold.
    let exact = array(&plan["base"]).is_empty() || array(&plan["deltas"]).is_empty();
    let mut buckets = BTreeMap::<u64, Bucket>::new();
    for field in ["base", "deltas"] {
        let segments = plan[field].as_array_mut().ok_or_else(invalid)?;
        for segment in segments.drain(..) {
            let number = segment["bucket"]
                .as_u64()
                .filter(|n| *n < 1 << bits)
                .ok_or_else(invalid)?;
            let bucket = buckets.entry(number).or_default();
            if field == "base" {
                bucket.base.push(segment);
            } else if bucket.delta.replace(segment).is_some() {
                return Err(invalid());
            }
        }
    }
    Ok(async_stream::try_stream! {
        let mut seen=0_u64;
        for bucket in buckets.into_values(){
            let overlay=match bucket.delta {
                Some(delta)=>FoldOverlay::new(load(delta).await?)?,
                None=>FoldOverlay::default(),
            };
            for segment in bucket.base {
                for row in load(segment).await? {
                    if let Some(record)=overlay.base(row){
                        seen+=1;
                        yield record;
                    }
                }
            }
            for record in overlay.remaining() {
                seen+=1;
                yield record;
            }
        }
        if exact && seen!=count {Err(Problem::invalid("Dataset record count mismatch."))?;}
    }
    .boxed())
}

async fn decode(segment: &Value, bytes: Vec<u8>) -> Result<Vec<Value>> {
    if segment["bytes"] != bytes.len() {
        return Err(Problem::invalid("Dataset segment size mismatch."));
    }
    Ok(grad_store::decode_fold_segment(bytes).await?)
}

pub(super) async fn embedded_records<'a>(store: &'a Store, spec: &Value) -> Result<Records<'a>> {
    snapshot_records(
        store,
        text(spec, "workspace_id"),
        text(spec, "dataset_id"),
        spec["dataset_version"].as_u64(),
    )
    .await
}

/// Planning and both worker modes must enumerate the same eligible tasks for a pinned version.
pub(super) async fn snapshot_records<'a>(
    store: &'a Store,
    ws: &str,
    id: &str,
    version: Option<u64>,
) -> Result<Records<'a>> {
    if let Some(version) = version {
        if let Some(plan) = store.folded_plan(ws, id, version).await? {
            let objects = store.objects()?;
            return plan_records(plan, move |segment| async move {
                let bytes = objects.get(text(&segment, "key")).await?;
                decode(&segment, bytes).await
            });
        }
    }
    let ds = store
        .dataset_records(ws, id, version)
        .await?
        .ok_or(StoreError::NotFound)?;
    Ok(futures_util::stream::iter(ds.records.into_iter().map(Ok)).boxed())
}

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

    pub(super) async fn records(&self, job: &Value) -> Result<Records<'_>> {
        let path = text(&job["dataset"], "download_url");
        if !path.starts_with("/v1/trainer-jobs/") {
            return Err(Problem::invalid("Invalid dataset read plan URL."));
        }
        let plan = self.request(path, None).await?;
        if plan["version"] != job["dataset"]["version"] {
            return Err(Problem::invalid("Dataset snapshot version mismatch."));
        }
        plan_records(plan, move |segment| async move {
            let address = text(&segment, "url");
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
            decode(&segment, bytes.to_vec()).await
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn folded_snapshot_matches_python_bucket_and_delta_fixtures() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../trainer/tests/fixtures/segments");
        let fixture: Value =
            serde_json::from_slice(&std::fs::read(root.join("py_plan.json")).unwrap()).unwrap();
        let expected: Vec<Value> =
            serde_json::from_slice(&std::fs::read(root.join("py_expected.json")).unwrap()).unwrap();
        let mut plan = json!({"format":"grad.dataset/2", "record_count":expected.len(),
            "bucket_bits":fixture["bits"], "base":[], "deltas":[]});
        for (bucket, files) in array(&fixture["base"]).iter().enumerate() {
            for file in array(files) {
                plan["base"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"bucket":bucket,"key":file["file"]}));
            }
            if let Some(file) = fixture["delta"][bucket]["file"].as_str() {
                plan["deltas"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"bucket":bucket,"key":file}));
            }
        }
        let mut stream = plan_records(plan, |file| {
            let path = root.join(file["key"].as_str().unwrap());
            async move { Ok(grad_store::decode_fold_segment(std::fs::read(path).unwrap()).await?) }
        })
        .unwrap();
        for row in expected {
            assert_eq!(stream.next().await.unwrap().unwrap(), row);
        }
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn folded_snapshot_order_is_stable_and_later_files_are_lazy() {
        let loaded = AtomicUsize::new(0);
        let plan = json!({"format":"grad.dataset/2","record_count":5,"bucket_bits":1,
            "base":[
                {"bucket":0,"data":[{"id":"a","scores":{"old":1}},{"id":"b","scores":{"base":1}},
                 {"id":"pending","metadata":{"score_update":true}}]},
                {"bucket":0,"data":[{"id":"c"}]},
                {"bucket":1,"data":[{"id":"d"}]}
            ],
            "deltas":[{"bucket":0,"data":[{"id":"b","metadata":{"score_update":true},"scores":{"new":2}},
                {"id":"a","scores":{"replacement":1}},{"id":"hidden","metadata":{"score_filter":{"provider_pending":true}}}]}]
        });
        let mut stream = plan_records(plan, |mut file| {
            loaded.fetch_add(1, Ordering::Relaxed);
            std::future::ready(Ok(std::mem::take(file["data"].as_array_mut().unwrap())))
        })
        .unwrap();
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first, json!({"id":"b","scores":{"base":1,"new":2}}));
        assert_eq!(loaded.load(Ordering::Relaxed), 2);
        let rest: Vec<Value> = futures_util::TryStreamExt::try_collect(stream)
            .await
            .unwrap();
        assert_eq!(
            rest,
            vec![
                json!({"id":"c"}),
                json!({"id":"a","scores":{"replacement":1}}),
                json!({"id":"d"})
            ]
        );
    }
}
