//! Single-replica Linux SSE load measurement. Build grad-server alongside this
//! binary. The same disposable stack handles baseline, load and reconnect.
use clap::Parser;
use futures_util::future::{join_all, try_join_all};
use grad_test_stack::{termination, with_stack, Args, Result};
use reqwest::{Client, Response};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    fs,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};
use tokio::{sync::watch, task::JoinSet, time::sleep};

#[derive(Parser)]
struct Load {
    #[arg(long, default_value_t = 1000)]
    streams: usize,
    #[arg(long, default_value = "50")]
    jobs: std::num::NonZeroUsize,
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u64).range(1..))]
    seconds: u64,
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u64).range(1..))]
    baseline_seconds: u64,
    #[arg(long, default_value_t = 0)]
    slow: usize,
    #[arg(long)]
    reconnect: bool,
}

#[derive(Deserialize)]
struct Stack {
    base_url: String,
    api_key: String,
    trainer_key: String,
    replicas: Vec<Replica>,
}
#[derive(Deserialize)]
struct Replica {
    pid: u32,
}

struct Api {
    stack: Stack,
    http: Client,
    db: tokio_postgres::Client,
    ticks: f64,
}

impl Api {
    async fn post(&self, path: &str, body: Value) -> Result<Value> {
        let key = if path.starts_with("/v1/trainer-jobs/") {
            &self.stack.trainer_key
        } else {
            &self.stack.api_key
        };
        let res = self
            .http
            .post(format!("{}{path}", self.stack.base_url))
            .bearer_auth(key)
            .timeout(Duration::from_secs(30))
            .json(&body)
            .send()
            .await?
            .error_for_status()?
            .bytes()
            .await?;
        Ok(if res.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&res)?
        })
    }

    async fn open(&self, run: &str, key: &str, last: Option<u64>) -> Result<Response> {
        let mut req = self
            .http
            .get(format!("{}/v1/runs/{run}/events", self.stack.base_url))
            .bearer_auth(key)
            .header("accept", "text/event-stream");
        if let Some(seq) = last {
            req = req.header("last-event-id", seq);
        }
        Ok(tokio::time::timeout(Duration::from_secs(60), req.send())
            .await??
            .error_for_status()?)
    }

    // Only the disposable API talks to this database. Filter the measurement
    // query itself out of both samples, including on a reconnect.
    async fn queries(&self) -> Result<i64> {
        Ok(self
            .db
            .query_one(
                "SELECT COALESCE(sum(calls),0)::bigint FROM pg_stat_statements
             WHERE dbid = (SELECT oid FROM pg_database WHERE datname=current_database())
               AND query NOT LIKE '%pg_stat_statements%'",
                &[],
            )
            .await?
            .get(0))
    }

    async fn sample(&self) -> Result<Sample> {
        let pid = self.stack.replicas[0].pid;
        let text = self
            .http
            .get(format!("{}/metrics", self.stack.base_url))
            .bearer_auth(grad_test_stack::METRICS_TOKEN)
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?;
        let progress = |metric: &str| -> f64 {
            text.lines()
                .filter(|l| {
                    l.starts_with(metric) && l.contains("route=\"/v1/trainer-jobs/:id/progress\"")
                })
                .filter_map(|line| line.split_whitespace().last()?.parse::<f64>().ok())
                .sum()
        };
        let stat = fs::read_to_string(format!("/proc/{pid}/stat"))?;
        let fields = stat
            .rsplit_once(") ")
            .ok_or("bad process stat")?
            .1
            .split_whitespace()
            .collect::<Vec<_>>();
        let cpu = (fields[11].parse::<f64>()? + fields[12].parse::<f64>()?) / self.ticks;
        Ok(Sample {
            queries: self.queries().await?,
            cpu,
            rss: rss(pid)?,
            progress_count: progress("grad_http_request_duration_seconds_count"),
            progress_sum: progress("grad_http_request_duration_seconds_sum"),
        })
    }

    async fn measure(&self, seconds: u64, writes: &Mutex<Writes>) -> Result<Value> {
        let before = self.sample().await?;
        let first = writes.lock().unwrap().rtts.len();
        let start = Instant::now();
        sleep(Duration::from_secs(seconds)).await;
        let elapsed = start.elapsed().as_secs_f64();
        let mut rtts = writes.lock().unwrap().rtts[first..].to_vec();
        let after = self.sample().await?;
        rtts.sort_unstable();
        let count = after.progress_count - before.progress_count;
        Ok(json!({
            "seconds": seconds,
            "db_queries_per_s": ((after.queries - before.queries) as f64 / elapsed).round() as i64,
            "writes_per_s": (rtts.len() as f64 / elapsed).round() as i64,
            "api_cpu_cores": ((after.cpu - before.cpu) * 1000.0 / elapsed).round()/1000.0,
            "api_rss_mb": after.rss,
            "write_rtt_ms": {"p50": percentile(&rtts, 50), "p95": percentile(&rtts, 95)},
            "write_server_ms": ((after.progress_sum - before.progress_sum) / count.max(1.0)*1000.0).round() as i64,
        }))
    }
}

fn percentile(times: &[i64], p: usize) -> Option<i64> {
    times.get(times.len() * p / 100).copied()
}

fn rss(pid: u32) -> Result<i64> {
    let status = fs::read_to_string(format!("/proc/{pid}/status"))?;
    let kb = status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:")?.split_whitespace().next())
        .ok_or("missing VmRSS")?
        .parse::<f64>()?;
    Ok((kb / 1024.).round() as i64)
}

struct Sample {
    queries: i64,
    cpu: f64,
    rss: i64,
    progress_count: f64,
    progress_sum: f64,
}
struct Writes {
    steps: Vec<u64>,
    rtts: Vec<i64>,
}
struct Job {
    id: String,
    worker: String,
    attempt: u64,
}

impl Job {
    async fn write(&self, api: &Api, slot: usize, writes: &Mutex<Writes>) -> Result<()> {
        let count = writes.lock().unwrap().steps.len();
        sleep(Duration::from_secs_f64(slot as f64 / count as f64)).await;
        let mut step = 0;
        loop {
            let start = Instant::now();
            step += 1;
            let timestamp = OffsetDateTime::now_utc().format(&Rfc3339)?;
            api.post(&format!("/v1/trainer-jobs/{}/progress", self.id), json!({
                "worker_id": self.worker, "attempt": self.attempt,
                "metric": {"step":step, "loss":1./(step+1) as f64, "tokens":step*10, "timestamp": timestamp}
            })).await?;
            {
                let mut writes = writes.lock().unwrap();
                writes.steps[slot] = step;
                writes.rtts.push(start.elapsed().as_millis() as i64);
            }
            sleep(Duration::from_secs(1).saturating_sub(start.elapsed())).await;
        }
    }
}

#[derive(Default)]
struct Stream {
    slot: usize,
    last: Option<u64>,
    steps: HashSet<u64>,
    duplicates: usize,
    latencies: Vec<i64>,
    error: Option<String>,
}

impl Stream {
    fn frame(&mut self, frame: &[u8], measuring: bool) -> Result<()> {
        let text = std::str::from_utf8(frame)?;
        if !text.lines().any(|l| l == "event: metric") {
            return Ok(());
        }
        let data = text
            .lines()
            .find_map(|l| l.strip_prefix("data: "))
            .ok_or("missing metric data")?;
        let event: Value = serde_json::from_str(data)?;
        let point = event.get("metric").unwrap_or(&event);
        self.last = Some(point["seq"].as_u64().ok_or("missing seq")?);
        if !self
            .steps
            .insert(point["step"].as_u64().ok_or("missing step")?)
        {
            self.duplicates += 1;
        }
        if measuring {
            let sent = OffsetDateTime::parse(
                point["timestamp"].as_str().ok_or("missing timestamp")?,
                &Rfc3339,
            )?;
            self.latencies
                .push((OffsetDateTime::now_utc() - sent).whole_milliseconds() as i64);
        }
        Ok(())
    }

    async fn consume(&mut self, mut response: Response, measuring: &AtomicBool) -> Result<()> {
        let mut buffer = vec![];
        while let Some(bytes) = response.chunk().await? {
            buffer.extend_from_slice(&bytes);
            while let Some(end) = buffer.windows(2).position(|s| s == b"\n\n") {
                self.frame(&buffer[..end], measuring.load(Ordering::Relaxed))?;
                buffer.drain(..end + 2);
            }
        }
        Err("stream closed before measurement ended".into())
    }
}

struct Readers {
    stop: watch::Sender<()>,
    tasks: JoinSet<Stream>,
}

impl Readers {
    async fn attach(
        api: &Api,
        runs: &[String],
        keys: &[String],
        streams: Vec<Stream>,
        measuring: Arc<AtomicBool>,
    ) -> Self {
        let (stop, _) = watch::channel(());
        let mut tasks = JoinSet::new();
        let connections = join_all(streams.into_iter().map(|stream| {
            let conn = api.open(&runs[stream.slot], &keys[stream.slot], stream.last);
            async move { (stream, conn.await) }
        }))
        .await;
        for (mut stream, result) in connections {
            let mut shutdown = stop.subscribe();
            let measuring = measuring.clone();
            tasks.spawn(async move {
                let read = async {stream.consume(result?, &measuring).await};
                tokio::select!{
                    _ = shutdown.changed() => (),
                    result = read => {if let Err(err) = result {stream.error=Some(err.to_string());}}
                }
                stream
            });
        }
        Self { stop, tasks }
    }
    async fn close(self) -> Vec<Stream> {
        drop(self.stop);
        self.tasks.join_all().await
    }
}

impl Load {
    async fn run(&self, api: Api) -> Result<()> {
        let count = self.jobs.get();
        let records = (0..20)
            .map(|i| {
                json!({"messages":[
                    {"role":"user","content":format!("q {i}?")},
                    {"role":"assistant","content":format!("answer {i}")}
                ]})
            })
            .collect::<Vec<_>>();
        api.post("/v1/datasets/load/records", json!({"records":records}))
            .await?;
        let mut runs = Vec::new();
        for i in 0..count {
            let run = api
                .post(
                    "/v1/runs",
                    json!({"dataset":"load","name":format!("load-{i}"),
                "recipe":{"kind":"sft","model":"test/tiny-qwen3","batch_size":4}}),
                )
                .await?;
            runs.push(run["id"].as_str().ok_or("missing run ID")?.to_owned());
        }
        let mut keys = Vec::new();
        for i in 0..count + self.slow.div_ceil(20) {
            let key = api
                .post(
                    "/v1/keys",
                    json!({"name":format!("load-{i}"),"scopes":["runs:read"]}),
                )
                .await?;
            keys.push(key["secret"].as_str().ok_or("missing read key")?.to_owned());
        }
        let mut jobs = Vec::new();
        for i in 0..count {
            let worker = format!("load-worker-{i}");
            let claim = json!({
                "worker_id": worker,
                "lease_seconds": 600,
                "kinds": ["train"],
                "capabilities": ["dataset_provider_snapshots"],
            });
            let value = api.post("/v1/trainer-jobs/claim", claim).await?;
            let job = &value["job"];
            jobs.push(Job {
                id: job["id"].as_str().ok_or("claim returned no job")?.into(),
                attempt: job["attempt"].as_u64().ok_or("missing attempt")?,
                worker,
            });
        }
        // Associate a stream with its actual writer even when claims arrive in
        // another order than the original submitted runs.
        let runs = jobs
            .iter()
            .map(|job| {
                if !runs.contains(&job.id) {
                    return Err("claim returned an unexpected run");
                }
                Ok(job.id.clone())
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let writes = Mutex::new(Writes {
            steps: vec![0; count],
            rtts: Vec::new(),
        });
        let writer = try_join_all(
            jobs.iter()
                .enumerate()
                .map(|(i, j)| j.write(&api, i, &writes)),
        );
        tokio::select! {
            r = writer => {r?; Err("writers stopped unexpectedly".into())},
            r = self.read(&api, &runs, &keys, &writes) => r
        }
    }

    async fn read(
        &self,
        api: &Api,
        runs: &[String],
        keys: &[String],
        writes: &Mutex<Writes>,
    ) -> Result<()> {
        let count = self.jobs.get();
        sleep(Duration::from_secs(2)).await;
        let baseline = api.measure(self.baseline_seconds, writes).await?;
        let streams = (0..self.streams)
            .map(|i| Stream {
                slot: i % count,
                ..Default::default()
            })
            .collect();
        let measuring = Arc::new(AtomicBool::new(false));
        let start = Instant::now();
        let mut readers = Readers::attach(api, runs, keys, streams, measuring.clone()).await;
        let attach = start.elapsed().as_millis();
        // Keep these connections alive without draining their bodies.
        let slow = join_all(
            (0..self.slow).map(|i| api.open(&runs[i % count], &keys[count + i / 20], None)),
        )
        .await;
        sleep(Duration::from_secs(3)).await;
        let first = writes.lock().unwrap().steps.clone();
        measuring.store(true, Ordering::Relaxed);
        let loaded = api.measure(self.seconds, writes).await?;
        measuring.store(false, Ordering::Relaxed);
        let mut reconnect = Value::Null;
        if self.reconnect {
            let streams = readers.close().await;
            let before = api.queries().await?;
            let start = Instant::now();
            readers = Readers::attach(api, runs, keys, streams, measuring).await;
            let reattach = start.elapsed().as_millis();
            sleep(Duration::from_secs(5)).await;
            reconnect = json!({"reattach_all_ms":reattach,"db_queries_first_5s":api.queries().await?-before,
                "api_rss_mb":rss(api.stack.replicas[0].pid)?});
        }
        let last = writes.lock().unwrap().steps.clone();
        sleep(Duration::from_secs(3)).await;
        let streams = readers.close().await;
        let lost: usize = streams
            .iter()
            .map(|s| {
                (first[s.slot] + 1..=last[s.slot])
                    .filter(|n| !s.steps.contains(n))
                    .count()
            })
            .sum();
        let mut times: Vec<i64> = streams
            .iter()
            .flat_map(|s| s.latencies.iter().copied())
            .collect();
        times.sort_unstable();
        let report = json!({
            "streams":self.streams,"jobs":count,"slow_streams":self.slow,"slow_opened":slow.iter().filter(|s|s.is_ok()).count(),
            "reconnect":reconnect,"stream_errors":streams.iter().filter(|s|s.error.is_some()).count(),
            "first_error":streams.iter().find_map(|s|s.error.as_ref()),"attach_all_ms":attach,
            "baseline":baseline,"loaded":loaded,
            "sse_queries_per_s":loaded["db_queries_per_s"].as_i64().unwrap()-baseline["db_queries_per_s"].as_i64().unwrap(),
            "latency_ms":{"samples":times.len(),"p50":percentile(&times,50),"p95":percentile(&times,95),
                "p99":percentile(&times,99),"max":times.last()},
            "lost":lost,"duplicated":streams.iter().map(|s|s.duplicates).sum::<usize>()
        });
        println!("{report}");
        Ok(())
    }
}

#[tokio::main(worker_threads = 4)]
async fn main() -> Result<()> {
    let load = Load::parse();
    let mut args = Args::parse_from(["grad-test-stack"]);
    args.load_jobs = Some(load.jobs.get());
    let ticks = std::process::Command::new("getconf")
        .arg("CLK_TCK")
        .output()?;
    let ticks = std::str::from_utf8(&ticks.stdout)?.trim().parse::<f64>()?;
    with_stack(args, termination(), |record, url| async move {
        let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls).await?;
        tokio::spawn(conn);
        db.batch_execute("CREATE EXTENSION pg_stat_statements")
            .await?;
        load.run(Api {
            stack: serde_json::from_value(record)?,
            http: Client::builder().no_proxy().build()?,
            db,
            ticks,
        })
        .await
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_uses_the_sequence_but_accounts_by_step() {
        let mut stream = Stream::default();
        stream.frame(b": keep-alive", false).unwrap();
        let event = br#"event: metric
data: {"seq":44,"metric":{"seq":44,"step":3,"timestamp":"2026-01-01T00:00:00Z"}}"#;
        stream.frame(event, false).unwrap();
        stream.frame(event, true).unwrap();
        assert_eq!(stream.last, Some(44));
        assert_eq!(stream.steps, HashSet::from([3]));
        assert_eq!(stream.duplicates, 1);
        assert_eq!(stream.latencies.len(), 1);
    }
}
