//! Claims reach /metrics. One test per binary: they are counted per
//! process, so the counts below are exact.
use grad_server::{migrate, serve_on, Config};
use grad_store::{Store, WorkerCapabilities, WorkerClaim};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::net::TcpListener;
use uuid::Uuid;

const KINDS: [&str; 6] = ["train", "trainer", "import", "sync", "dataset", "eval"];

#[tokio::test]
async fn every_claim_function_counts_its_kind() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let schema = format!("grad_claims_{}", Uuid::new_v4().simple());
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

fn worker<'a>(name: &'a str, gpu: &'a Value, interactive: bool) -> WorkerClaim<'a> {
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
    // A second dataset, whose version an inline push makes ready at once.
    store
        .push_records("a", "pushed", &[json!({"prompt":"three"})], json!({}), None)
        .await
        .unwrap();
    // A legacy dataset, whose JSONL part an import converts before its claim.
    store.create_dataset("a", "old", &json!({})).await.unwrap();
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    std::io::Write::write_all(&mut gz, b"{\"id\":\"one\",\"prompt\":\"old\"}\n").unwrap();
    store
        .objects()
        .unwrap()
        .put("ws/a/old.jsonl.gz", gz.finish().unwrap())
        .await
        .unwrap();
    let ds = store
        .dataset_records("a", "examples", None)
        .await
        .unwrap()
        .unwrap();
    let plan = json!({"estimated_steps":1,"price_per_million_tokens":2.0,"min_gpu_memory_gb":null,
        "resolved_config":{"name":"timed","recipe_kind":"sft","model":"tiny","max_seq_len":300}});
    let mut runs = Vec::new();
    for _ in 0..3 {
        let run = store.create_run("a", &ds, &plan, None, None).await.unwrap();
        runs.push(run["id"].as_str().unwrap().to_owned());
    }
    let (pg, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    // One job of every other kind, and every job claimable for an hour, the
    // runs in order. The import, the first one claimable, converts a legacy
    // part, and import2 waited out a retry until 10 minutes ago: both still
    // waiting. The last run's pinned base artifact is missing: its claim
    // fails it.
    pg.batch_execute(&format!(
        "INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at)
         SELECT id,'a',kind,'queued',3,payload::jsonb,now(),now() FROM (VALUES
           ('import','import','{{}}'),
           ('import2','import','{{}}'),
           ('sync','import','{{}}'),
           ('sync2','import','{{}}'),
           ('eval','eval','{{}}'),
           ('trainer','trainer','{{}}'),
           ('dataset','dataset','{{\"op\":\"fold\",\"dataset_id\":\"missing\"}}')
         ) AS j(id,kind,payload);
         INSERT INTO grad_evals(id,name,models,model_targets,dataset_id,dataset_name,dataset_version,rubric,samples,temperature,max_tokens,pass_threshold)
            SELECT 'eval','demo','[\"m\"]','{{}}',id,name,version,'[]',1,0,100,0.5 FROM grad_datasets WHERE name='examples';
         INSERT INTO grad_trainers(id,name,model,adapter,max_cost_usd,idle_timeout_s,max_seq_len,price_per_million_tokens)
            VALUES ('trainer','trainer','test/tiny-qwen3','{{}}',1,60,128,0);
         UPDATE grad_runs SET resolved_config=resolved_config||
            '{{\"base_artifact\":{{\"id\":\"missing\",\"sha256\":\"{}\"}}}}' WHERE id='{}';
         UPDATE grad_jobs SET created_at=now()-interval '1 hour',updated_at=now()-interval '1 hour';
         UPDATE grad_datasets SET version=1,ready_version=1,record_count=1 WHERE name='old';
         INSERT INTO grad_dataset_versions(dataset_id,version,state,created_at,ready_at)
            SELECT id,1,'ready',now(),now() FROM grad_datasets WHERE name='old';
         INSERT INTO grad_dataset_parts(dataset_id,version,key,count,created_at,format)
            SELECT id,1,'ws/a/old.jsonl.gz',1,now(),'jsonl' FROM grad_datasets WHERE name='old';
         UPDATE grad_jobs SET created_at=created_at-interval '1 second',
           payload=jsonb_build_object('dataset_id',(SELECT id FROM grad_datasets WHERE name='old')) WHERE id='import';
         UPDATE grad_jobs SET payload=jsonb_build_object('retry_at',now()-interval '10 minutes') WHERE id='import2';
         -- A provider sync waited for its dataset's pending version, ready 5
         -- minutes ago. Another's version was pushed ready: it waited all along.
         UPDATE grad_jobs j SET payload=jsonb_build_object('dataset_id',d.id,
           'source',jsonb_build_object('kind','provider','source_id','src'))
           FROM grad_datasets d WHERE (j.id,d.name) IN (('sync','examples'),('sync2','pushed'));
         UPDATE grad_dataset_versions v SET created_at=now()-interval '20 minutes',
           ready_at=now()-interval '5 minutes' FROM grad_datasets d WHERE d.id=v.dataset_id AND d.name='examples';
         -- An inline push then makes version 2 ready at once: the sync pins it,
         -- and still waited from version 1's release.
         INSERT INTO grad_dataset_versions(dataset_id,version,state,record_count,created_at,ready_at)
           SELECT id,2,'ready',record_count,now()-interval '1 minute',now()-interval '1 minute'
           FROM grad_datasets WHERE name='examples';
         UPDATE grad_datasets SET version=2,ready_version=2 WHERE name='examples';
         -- The eval waits on its client's outputs.
         UPDATE grad_jobs SET status='awaiting_outputs' WHERE id='eval';
         -- A trainer op submitted before the first claim writes updated_at: the wait goes on.
         UPDATE grad_jobs SET updated_at=now() WHERE id='trainer';
         UPDATE grad_jobs SET created_at=created_at-interval '2 seconds' WHERE id='{}';
         UPDATE grad_jobs SET created_at=created_at-interval '1 second' WHERE id='{}';",
        "0".repeat(64),
        runs[2],
        runs[0],
        runs[1]
    ))
    .await
    .unwrap();
    let jobs: i64 = pg
        .query_one("SELECT count(*) FROM grad_jobs", &[])
        .await
        .unwrap()
        .get(0);
    assert_eq!(jobs, 10, "only the jobs this test claims");

    // Each claim function claims its kind.
    let local = store.claim_run("local").await.unwrap().unwrap();
    let gpu = json!(null);
    let job = store
        .claim_training(&worker("remote", &gpu, false))
        .await
        .unwrap()
        .unwrap();
    let remote = job["id"].as_str().unwrap().to_owned();
    assert_eq!(
        (local.id.as_str(), remote.as_str()),
        (runs[0].as_str(), runs[1].as_str())
    );
    // The client's outputs are in: the eval is claimable now.
    store
        .transition_eval(
            "eval",
            &grad_store::evals::Guard::Client {
                workspace: "a",
                status: "awaiting_outputs",
            },
            "queued",
            None,
            None,
        )
        .await
        .unwrap();
    assert!(store
        .claim_eval("eval", "eval", 60)
        .await
        .unwrap()
        .is_some());
    // The import's first poll converts its part, without a claim.
    let req = json!({"worker_id":"import","worker_key":"import"});
    assert!(store.claim_import(&req).await.unwrap().is_none());
    let converted: i64 = pg
        .query_one(
            "SELECT count(*) FROM grad_dataset_parts p JOIN grad_datasets d ON d.id=p.dataset_id
            WHERE d.name='old' AND p.format='parquet'",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(converted, 1, "the first poll converts the import's part");
    for name in ["import", "import2", "sync", "sync2"] {
        let req = json!({"worker_id":name,"worker_key":name});
        assert!(store.claim_import(&req).await.unwrap().is_some());
    }
    // The sync pinned the inline-pushed head, version 2, and still waited from
    // version 1's release.
    let pinned: Option<String> = pg
        .query_one(
            "SELECT payload->>'source_version' FROM grad_jobs WHERE id='sync'",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(pinned.as_deref(), Some("2"));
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
    // A claim that fails the run on its base artifact still claimed it.
    assert!(store
        .claim_training(&worker("base", &gpu, false))
        .await
        .unwrap()
        .is_none());
    // A requeued run's next claim is an attempt, not a first claim.
    let lease = json!({"worker_id":"remote","worker_key":"remote","attempt":1,
        "reason":"compute_reclaimed"});
    store.interrupt_training(&remote, &lease).await.unwrap();
    let again = store
        .claim_training(&worker("again", &gpu, false))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        (again["id"].as_str(), again["attempt"].as_i64()),
        (Some(remote.as_str()), Some(2))
    );
    // A run cancelled while queued and resumed two days later waits from the
    // resume, not from its creation.
    let run = store.create_run("a", &ds, &plan, None, None).await.unwrap();
    let run = run["id"].as_str().unwrap();
    pg.execute(
        "UPDATE grad_jobs SET created_at=now()-interval '2 days',updated_at=now()-interval '2 days'
         WHERE id=$1",
        &[&run],
    )
    .await
    .unwrap();
    store.cancel_run("a", run).await.unwrap();
    store.resume_training("a", run, None).await.unwrap();
    let resumed = store
        .claim_training(&worker("resumed", &gpu, false))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        (resumed["id"].as_str(), resumed["attempt"].as_i64()),
        (Some(run), Some(1))
    );

    let text = scrape(&url, tmp.path()).await;
    // Each kind's attempts, first claims and cumulative buckets around their
    // waits: an hour, 5 minutes for the sync released by its version, seconds
    // for the eval and the resumed run.
    let hour = &[("3600", 0), ("7200", 1)][..];
    for (kind, attempts, claims, buckets) in [
        ("train", 5, 4, &[("60", 1), ("3600", 1), ("7200", 4)][..]),
        ("trainer", 1, 1, hour),
        ("import", 2, 2, &[("3600", 0), ("7200", 2)]),
        (
            "sync",
            2,
            2,
            &[("300", 0), ("600", 1), ("3600", 1), ("7200", 2)],
        ),
        ("dataset", 1, 1, hour),
        ("eval", 1, 1, &[("60", 1)]),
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
        for (le, n) in buckets {
            line(
                &text,
                &format!(r#"grad_job_claim_latency_seconds_bucket{{{tags},le="{le}"}} {n}"#),
            );
        }
    }
    let bounds: Vec<_> = text
        .lines()
        .filter_map(|l| {
            l.strip_prefix(r#"grad_job_claim_latency_seconds_bucket{kind="train",le=""#)
        })
        .map(|l| l.split('"').next().unwrap())
        .collect();
    assert_eq!(
        bounds,
        [
            "1", "5", "15", "30", "60", "120", "300", "600", "1800", "3600", "7200", "21600",
            "86400", "+Inf"
        ]
    );
}
