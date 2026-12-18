//! Claims and run phases reach /metrics. One test per binary: they are
//! counted per process, so the counts below are exact.
use grad_server::{migrate, serve_on, Config};
use grad_store::{JobPolicy, Store, WorkerCapabilities, WorkerClaim};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::net::TcpListener;
use uuid::Uuid;

const KINDS: [&str; 6] = ["train", "trainer", "import", "sync", "dataset", "eval"];

#[tokio::test]
async fn claims_and_run_phases_are_timed() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let schema = format!("grad_timing_{}", Uuid::new_v4().simple());
    db.batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let sep = if url.contains('?') { '&' } else { '?' };
    let result = tokio::spawn(exercise(format!(
        "{url}{sep}options=-csearch_path%3D{schema}"
    )))
    .await;
    db.batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    result.unwrap();
}

fn line(text: &str, line: &str) {
    assert!(
        text.lines().any(|l| l == line),
        "{line} missing from {text}"
    );
}

/// Start a server, scrape /metrics once and stop it, with its background
/// loops: nothing else claims or queues jobs meanwhile.
async fn scrape(url: &str, storage: &std::path::Path) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let config = Config::new(
        url.to_owned(),
        &hex::encode(Sha256::digest(Uuid::new_v4().to_string())),
    )
    .unwrap()
    .with_storage_dir(storage.to_owned());
    let server = tokio::spawn(serve_on(listener, config));
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap();
    let text = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Ok(res) = http.get(format!("http://{addr}/metrics")).send().await {
                break res.text().await.unwrap();
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    server.abort();
    let _ = server.await;
    text
}

fn worker<'a>(name: &'a str, gpu: &'a serde_json::Value, interactive: bool) -> WorkerClaim<'a> {
    WorkerClaim {
        gpu_grant: None,
        worker: name,
        key: name,
        seconds: 120,
        gpu,
        capabilities: WorkerCapabilities {
            recipes: None,
            models: None,
            memory_gb: None,
            cpu: false,
            fallback: false,
            interactive,
        },
    }
}

async fn exercise(url: String) {
    migrate(&url).await.unwrap();
    let tmp = tempfile::tempdir().unwrap();
    // Before any claim, every kind's counter is already exported.
    let fresh = scrape(&url, tmp.path()).await;
    for kind in KINDS {
        line(
            &fresh,
            &format!(r#"grad_job_attempts_total{{kind="{kind}"}} 0"#),
        );
    }

    let store = Store::connect(&url)
        .await
        .unwrap()
        .with_blob_dir(tmp.path());
    store
        .push_records(
            "a",
            "examples",
            &[json!({"prompt":"one","completion":"two"})],
            json!({}),
            None,
        )
        .await
        .unwrap();
    let ds = store
        .dataset_records("a", "examples", None)
        .await
        .unwrap()
        .unwrap();
    let plan = json!({"estimated_steps":1,"price_per_million_tokens":2.0,"min_gpu_memory_gb":null,
        "resolved_config":{"name":"timed","recipe_kind":"sft","model":"tiny","max_seq_len":300}});
    for _ in 0..2 {
        store.create_run("a", &ds, &plan, None, None).await.unwrap();
    }
    let (pg, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    // One job of every other kind, and every job an hour old.
    pg.batch_execute(
        "INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at)
         SELECT id,'a',kind,'queued',3,payload::jsonb,now(),now() FROM (VALUES
           ('import','import','{}'),
           ('sync','import','{\"source\":{\"source_id\":\"src\"}}'),
           ('eval','eval','{}'),
           ('trainer','trainer','{}'),
           ('dataset','dataset','{\"op\":\"fold\",\"dataset_id\":\"missing\"}')
         ) AS j(id,kind,payload);
         INSERT INTO grad_evals(id,name,models,model_targets,dataset_id,dataset_name,dataset_version,rubric,samples,temperature,max_tokens,pass_threshold)
            SELECT 'eval','demo','[\"m\"]','{}',id,name,version,'[]',1,0,100,0.5 FROM grad_datasets;
         INSERT INTO grad_trainers(id,name,model,adapter,max_cost_usd,idle_timeout_s,max_seq_len,price_per_million_tokens)
            VALUES ('trainer','trainer','test/tiny-qwen3','{}',1,60,128,0);
         UPDATE grad_jobs SET created_at=now()-interval '1 hour';
         UPDATE grad_job_events SET created_at=now()-interval '1 hour';",
    )
    .await
    .unwrap();
    let jobs: i64 = pg
        .query_one("SELECT count(*) FROM grad_jobs", &[])
        .await
        .unwrap()
        .get(0);
    assert_eq!(jobs, 7, "only the jobs this test claims");

    // Each claim function claims its kind.
    let local = store.claim_run("local").await.unwrap().unwrap();
    store
        .metric(&local, &json!({"step":1,"tokens":10}))
        .await
        .unwrap();
    let gpu = json!(null);
    let job = store
        .claim_training(&worker("remote", &gpu, false))
        .await
        .unwrap()
        .unwrap();
    let remote = job["id"].as_str().unwrap();
    assert_ne!(remote, local.id);
    assert!(store
        .claim_eval("eval", "eval", 60)
        .await
        .unwrap()
        .is_some());
    for name in ["import", "sync"] {
        let req = json!({"worker_id":name,"worker_key":name});
        assert!(store.claim_import(&req).await.unwrap().is_some());
    }
    // A fold with nothing to fold completes in its claim. It still claimed.
    let fold = json!({"worker_id":"dataset","worker_key":"dataset"});
    assert!(store.claim_fold(&fold).await.unwrap().is_none());
    assert!(store
        .claim_trainer(&worker("trainer", &gpu, true))
        .await
        .unwrap()
        .is_some());
    // A claim replayed after a lost response is the same attempt.
    store
        .claim_training(&worker("remote", &gpu, false))
        .await
        .unwrap()
        .unwrap();

    // The remote run moves through starting, loading_model and training.
    let backdate = |id: &str, phase: &'static str, seconds: u32| {
        let (pg, id) = (&pg, id.to_owned());
        async move {
            pg.execute(
                &format!(
                    "UPDATE grad_job_events SET created_at=created_at-interval '{seconds} seconds'
                     WHERE job_id=$1 AND type='phase' AND payload->>'phase'=$2"
                ),
                &[&id, &phase],
            )
            .await
            .unwrap();
        }
    };
    let lease = json!({"worker_id":"remote","worker_key":"remote","attempt":1});
    let report = |phase: &str| {
        let mut report = lease.clone();
        report["type"] = json!("phase");
        report["phase"] = json!(phase);
        report["step"] = json!(0);
        report
    };
    store
        .training_event(remote, &report("loading_model"))
        .await
        .unwrap();
    // A retried report is stored once and times nothing.
    store
        .training_event(remote, &report("loading_model"))
        .await
        .unwrap();
    backdate(remote, "loading_model", 3).await;
    store
        .training_event(remote, &report("training"))
        .await
        .unwrap();
    // The first step repeats the phase: training is timed from the report.
    backdate(remote, "training", 10).await;
    let claim = store.training_lease(remote, &lease).await.unwrap();
    store
        .metric(&claim, &json!({"step":1,"tokens":10}))
        .await
        .unwrap();
    // The attempt ending closes its last phase, and so does a cancel.
    store
        .complete(&claim, Err("Training failed"))
        .await
        .unwrap();
    backdate(&local.id, "training", 10).await;
    store.cancel_run("a", &local.id).await.unwrap();

    // A requeued attempt's wait is timed when the next attempt claims it. As
    // in the TypeScript server, the phase it was interrupted in is not.
    let run = store.create_run("a", &ds, &plan, None, None).await.unwrap();
    let run = run["id"].as_str().unwrap();
    pg.execute(
        "UPDATE grad_jobs SET created_at=now()-interval '1 hour' WHERE id=$1",
        &[&run],
    )
    .await
    .unwrap();
    for attempt in [1, 2] {
        backdate(run, "queued", 3600).await;
        let job = store
            .claim_training(&worker("retry", &gpu, false))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (job["id"].as_str(), job["attempt"].as_i64()),
            (Some(run), Some(attempt))
        );
        if attempt == 1 {
            let lease = json!({"worker_id":"retry","worker_key":"retry","attempt":1,
                "reason":"compute_reclaimed"});
            store.interrupt_training(run, &lease).await.unwrap();
        }
    }
    // A worker that cancels its attempt ends the phase it was in.
    let cancel = json!({"worker_id":"retry","worker_key":"retry","attempt":2,"status":"cancelled"});
    store.interrupt_training(run, &cancel).await.unwrap();

    // A run cancelled while queued and resumed later waits from the resume.
    let run = store.create_run("a", &ds, &plan, None, None).await.unwrap();
    let run = run["id"].as_str().unwrap();
    pg.execute(
        "UPDATE grad_jobs SET created_at=now()-interval '1 hour' WHERE id=$1",
        &[&run],
    )
    .await
    .unwrap();
    backdate(run, "queued", 86400).await;
    store.cancel_run("a", run).await.unwrap();
    store.resume_training("a", run, None).await.unwrap();
    let job = store
        .claim_training(&worker("resumed", &gpu, false))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(job["id"].as_str(), Some(run));

    // Event retention keeps a waiting run's phases: its wait is still timed.
    let run = store.create_run("a", &ds, &plan, None, None).await.unwrap();
    let run = run["id"].as_str().unwrap();
    pg.execute(
        "UPDATE grad_jobs SET created_at=now()-interval '1 hour' WHERE id=$1",
        &[&run],
    )
    .await
    .unwrap();
    backdate(run, "queued", 2 * 86400).await;
    store
        .clone()
        .with_job_policy(JobPolicy {
            event_days: 1,
            ..JobPolicy::default()
        })
        .maintain_jobs()
        .await
        .unwrap();
    let job = store
        .claim_training(&worker("pruned", &gpu, false))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(job["id"].as_str(), Some(run));

    let text = scrape(&url, tmp.path()).await;
    for (kind, attempts, claims) in [
        ("train", 6, 5),
        ("trainer", 1, 1),
        ("import", 1, 1),
        ("sync", 1, 1),
        ("dataset", 1, 1),
        ("eval", 1, 1),
    ] {
        let tags = format!(r#"kind="{kind}""#);
        line(
            &text,
            &format!("grad_job_attempts_total{{{tags}}} {attempts}"),
        );
        line(
            &text,
            &format!("grad_job_claim_latency_seconds_count{{{tags}}} {claims}"),
        );
        line(
            &text,
            &format!(r#"grad_job_claim_latency_seconds_bucket{{{tags},le="3600"}} 0"#),
        );
        line(
            &text,
            &format!(r#"grad_job_claim_latency_seconds_bucket{{{tags},le="7200"}} {claims}"#),
        );
    }
    // Each phase's count, and cumulative buckets around its durations. The
    // resumed run's wait is the one queued sample under an hour, and the
    // retained one the one over the last bound.
    for (phase, count, buckets) in [
        ("queued", 6, &[("3600", 1), ("14400", 5), ("+Inf", 6)][..]),
        ("starting", 3, &[]),
        ("loading_model", 1, &[("2.5", 0), ("5", 1)]),
        ("training", 2, &[("10", 0), ("20", 2)]),
        ("evaluating", 0, &[]),
    ] {
        let tags = format!(r#"phase="{phase}""#);
        line(
            &text,
            &format!("grad_run_phase_duration_seconds_count{{{tags}}} {count}"),
        );
        for (le, n) in buckets {
            line(
                &text,
                &format!(r#"grad_run_phase_duration_seconds_bucket{{{tags},le="{le}"}} {n}"#),
            );
        }
    }
    let bounds: Vec<_> = text
        .lines()
        .filter_map(|l| {
            l.strip_prefix(r#"grad_run_phase_duration_seconds_bucket{phase="loading_model",le=""#)
        })
        .map(|l| l.split('"').next().unwrap())
        .collect();
    assert_eq!(
        bounds,
        [
            "0.5", "1", "2.5", "5", "10", "20", "30", "60", "120", "300", "600", "1800", "3600",
            "14400", "+Inf"
        ]
    );
}
