//! Exercise the real metrics listener and KEDA queue projection over PostgreSQL.
use reqwest::Client;
use serde_json::Value;
use std::time::Duration;
use tokio::{
    net::TcpListener,
    process::Command,
    time::{sleep, timeout},
};
use uuid::Uuid;

#[tokio::test]
async fn metrics_listener() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let (client, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let schema = format!("telemetry_{}", Uuid::new_v4().simple());
    client
        .batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let sep = if url.contains('?') { '&' } else { '?' };
    let task = tokio::spawn(exercise(format!(
        "{url}{sep}options=-csearch_path%3D{schema}"
    )))
    .await;
    client
        .batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    task.unwrap();
}

async fn exercise(url: String) {
    grad_server::migrate(&url).await.unwrap();
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    db.batch_execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at)
      SELECT id,'example',kind,status,3,now(),now() FROM (VALUES
          ('leased','train','running'),('waiting','train','queued'),('train','train','queued'),('blocked','train','queued'),
          ('sampler','trainer','queued'),('import','import','queued'),('sync','import','queued'),
          ('dataset','dataset','queued'),('eval','eval','queued'),('closed','trainer','completed')
      ) AS j(id,kind,status);
      UPDATE grad_jobs SET worker_id='worker',lease_expires_at=now()+interval '60 seconds' WHERE id='leased';
      UPDATE grad_jobs SET waiting_on='eval' WHERE id='blocked';
      UPDATE grad_jobs SET payload='{\"source\":{\"source_id\":\"seed\"}}' WHERE id='sync';
      INSERT INTO grad_job_events(job_id,attempt,type,key,step,payload,created_at) VALUES
          ('waiting',0,'phase','wait',0,'{\"phase\":\"waiting_for_compute\"}',now());").await.unwrap();
    let http = Client::builder()
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let token = Uuid::new_v4().to_string();
    for mode in ["public", "separate", "disabled"] {
        let public = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let private = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = public.local_addr().unwrap();
        let internal = private.local_addr().unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_grad-server"));
        command
            .env_clear()
            .envs(std::env::vars_os().filter(|(k, _)| k == "LLVM_PROFILE_FILE"))
            .env("DATABASE_URL", &url)
            .env("PORT", addr.port().to_string())
            .env("UI_ENABLED", "0")
            .env("GRAD_STORAGE_DIR", tmp.path())
            .env("AUTH_MODE", "none")
            .env("DEFAULT_WORKSPACE_ID", "example")
            .env("GRAD_MAX_QUEUED_PER_WORKSPACE", "1")
            .env("GRAD_MAX_RUNNING_PER_WORKSPACE_TRAIN", "2")
            .kill_on_drop(true);
        if mode == "separate" {
            command
                .env("METRICS_TOKEN", &token)
                .env("METRICS_PORT", internal.port().to_string())
                .env("METRICS_WORKSPACE_LABEL", "1");
        } else if mode == "disabled" {
            command.env("METRICS_ENABLED", "0");
        }
        drop((public, private));
        let mut worker = command.spawn().unwrap();
        timeout(Duration::from_secs(12), async {
            while http
                .get(format!("http://{addr}/health/ready"))
                .send()
                .await
                .is_err()
            {
                assert!(worker.try_wait().unwrap().is_none());
                sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .unwrap();
        // The queue is full in the seeded workspace, even with metrics off.
        let refusal = http
            .post(format!("http://{addr}/v1/datasets/queued/imports"))
            .json(&serde_json::json!({"source":{"kind":"hf","repo":"example/data"}}))
            .send()
            .await
            .unwrap();
        assert_eq!(refusal.status(), 429);
        assert_eq!(
            refusal.json::<Value>().await.unwrap()["code"],
            "queue_limit"
        );
        let url = format!("http://{addr}/metrics");
        if mode != "public" {
            assert_eq!(http.get(&url).send().await.unwrap().status(), 404);
            assert_eq!(
                http.get(format!("{url}/queue"))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                404
            );
        }
        if mode == "disabled" {
            worker.kill().await.unwrap();
            continue;
        }
        let base = if mode == "separate" {
            format!("http://{internal}/metrics")
        } else {
            url
        };
        if mode == "separate" {
            assert_eq!(
                http.get(format!("http://{internal}/health/ready"))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                404
            );
            for route in ["", "/queue"] {
                let denied = http.get(format!("{base}{route}")).send().await.unwrap();
                assert_eq!(denied.status(), 401);
                assert_eq!(
                    denied.headers()["www-authenticate"],
                    "Bearer realm=\"metrics\""
                );
                assert_eq!(
                    http.get(format!("{base}{route}"))
                        .bearer_auth("invalid")
                        .send()
                        .await
                        .unwrap()
                        .status(),
                    401
                );
            }
        }
        let get = |route: &str| {
            let req = http.get(format!("{base}{route}"));
            if mode == "separate" {
                req.bearer_auth(&token)
            } else {
                req
            }
        };
        let res = get("").send().await.unwrap();
        assert_eq!(res.status(), 200);
        assert!(res.headers()["content-type"]
            .to_str()
            .unwrap()
            .contains("text/plain"));
        let text = res.text().await.unwrap();
        for line in [
            "grad_queue_limit_rejections_total{kind=\"import\"} 1",
            "grad_jobs_open{kind=\"train\"} 2",
            "grad_jobs{kind=\"train\",status=\"blocked\"} 1",
            "grad_workers_online{kind=\"train\"} 1",
            "grad_jobs_open{kind=\"sync\"} 1",
            "grad_jobs_over_workspace_limit{kind=\"train\"} 1",
        ] {
            assert!(text.contains(line), "{line} missing from {text}");
        }
        assert_eq!(text.contains("workspace=\"example\""), mode == "separate");
        assert!(text.contains(
            "grad_http_requests_total{method=\"GET\",route=\"/health/ready\",status_class=\"2xx\"}"
        ));
        for (kinds, open) in [
            ("", 6),
            ("?kinds=train,trainer", 3),
            ("?kinds=eval", 1),
            ("?kinds=import,dataset", 3),
            ("?kinds=unknown", 0),
        ] {
            let depth: Value = get(&format!("/queue{kinds}"))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(depth["open"], open);
            assert!(depth["sampled_at"].is_string());
            if kinds.is_empty() {
                assert_eq!(depth["queued"], 5);
                assert_eq!(depth["waiting_for_compute"], 1);
                assert_eq!(depth["running"], 1);
            }
        }
        worker.kill().await.unwrap();
    }
}
