//! Integrations and observability sources against an in-process mock server.

mod support;

use grad::*;
use serde_json::{json, Value};
use std::time::Duration;
use support::mock::{MockServer, Reply};

fn client(url: &str) -> Client {
    Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(url)
        .api_key("grad_test_key")
        .retry_base_delay(Duration::from_millis(5))
        .build()
        .unwrap()
}

fn fixture() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/wire/sdk-parity.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn job() -> Value {
    json!({"id": "imp_7c1d", "dataset": "support-prod", "status": "queued",
           "source": {"kind": "provider", "source_id": "src_01J9X", "full": false}})
}

fn problem_with(status: u16, code: &str, extra: Value) -> Reply {
    let mut body = json!({"type": "about:blank", "title": "x", "status": status, "code": code,
                          "detail": format!("{code} detail"), "request_id": "req_mock"});
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    Reply::json(status, body)
}

#[tokio::test]
async fn integrations_create_test_update_list_delete() {
    let fx = fixture();
    let integration = fx["responses"]["integration"].clone();
    let used_by = integration["used_by"].clone();
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/integrations") => Reply::json(201, integration.clone()),
        ("GET", "/v1/integrations/langfuse-prod")
        | ("PATCH", "/v1/integrations/langfuse-prod")
        | ("POST", "/v1/integrations/langfuse-prod/test") => Reply::json(200, integration.clone()),
        ("GET", "/v1/integrations") => Reply::json(
            200,
            json!({"data": [integration.clone()], "next_cursor": null}),
        ),
        ("DELETE", "/v1/integrations/unused") => Reply::bytes(204, vec![], vec![]),
        ("DELETE", "/v1/integrations/langfuse-prod") => problem_with(
            409,
            "integration_in_use",
            json!({"used_by": used_by.clone()}),
        ),
        _ => Reply::problem(404, "integration_not_found", "no such integration"),
    });
    let c = client(&srv.url);

    let lf = c
        .integrations()
        .create(
            &CreateIntegration::new("langfuse")
                .name("langfuse-prod")
                .host("https://cloud.langfuse.com")
                .credentials(Credentials::langfuse("pk-lf-fake", "sk-lf-fake")),
        )
        .await
        .unwrap();
    assert_eq!(
        (lf.name.as_str(), lf.provider.as_str()),
        ("langfuse-prod", "langfuse")
    );
    assert_eq!(
        srv.last("POST", "/v1/integrations").unwrap().json(),
        json!({"provider": "langfuse", "name": "langfuse-prod", "host": "https://cloud.langfuse.com",
               "credentials": {"public_key": "pk-lf-fake", "secret_key": "sk-lf-fake"}})
    );
    c.integrations()
        .create(&CreateIntegration::new("mlflow").host("https://mlflow.internal"))
        .await
        .unwrap();
    assert_eq!(
        srv.last("POST", "/v1/integrations").unwrap().json(),
        json!({"provider": "mlflow", "host": "https://mlflow.internal"})
    );
    assert_eq!(
        c.integrations()
            .create(&CreateIntegration::default())
            .await
            .unwrap_err()
            .code(),
        "invalid_input"
    );

    let tested = c.integrations().test(&lf).await.unwrap();
    assert_eq!(tested.status, "failing");
    assert!(tested.last_error.is_some());
    assert_eq!(srv.count("POST", "/v1/integrations/langfuse-prod/test"), 1);

    // Rotation sends only the fields given; a reset host is an explicit null.
    c.integrations()
        .update(
            "langfuse-prod",
            &IntegrationUpdate::credentials(Credentials {
                secret_key: Some("sk-lf-new".into()),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    assert_eq!(
        srv.last("PATCH", "/v1/integrations/langfuse-prod")
            .unwrap()
            .json(),
        json!({"credentials": {"secret_key": "sk-lf-new"}})
    );
    c.integrations()
        .update(
            &lf,
            &IntegrationUpdate {
                host: Some(None),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        srv.last("PATCH", "/v1/integrations/langfuse-prod")
            .unwrap()
            .json(),
        json!({"host": null})
    );

    assert_eq!(c.integrations().get("langfuse-prod").await.unwrap(), lf);
    assert_eq!(
        c.integrations().list_all(Some("langfuse")).await.unwrap(),
        vec![lf.clone()]
    );
    assert!(srv
        .last("GET", "/v1/integrations")
        .unwrap()
        .query()
        .contains("provider=langfuse"));
    assert_eq!(
        c.integrations()
            .list(None, &ListParams::default())
            .await
            .unwrap()
            .data
            .len(),
        1
    );
    assert!(!srv
        .last("GET", "/v1/integrations")
        .unwrap()
        .query()
        .contains("provider"));

    c.integrations().delete("unused").await.unwrap();
    let e = c.integrations().delete(&lf).await.unwrap_err();
    assert!(matches!(e, Error::Conflict(_)), "{:?}", e);
    assert_eq!(e.code(), "integration_in_use");
    let usage = e.used_by().unwrap();
    assert_eq!(usage.count, 2);
    assert_eq!(usage.sources[0].dataset, "support-prod");
    assert_eq!(usage.runs[0].name, "support-sft");
    assert!(e.integration_choices().is_none());

    let e = c.integrations().get("other").await.unwrap_err();
    assert!(matches!(e, Error::NotFound(_)), "{:?}", e);
    assert!(e.used_by().is_none());
    assert!(c.integrations().get("..").await.is_err());
}

#[test]
fn credentials_never_print() {
    let creds = Credentials::langfuse("pk-lf-visible", "sk-lf-hidden-value");
    let dbg = format!(
        "{:?}",
        CreateIntegration::new("langfuse").credentials(creds)
    );
    assert!(
        !dbg.contains("sk-lf-hidden-value") && !dbg.contains("pk-lf-visible"),
        "{dbg}"
    );
    assert!(dbg.contains("[REDACTED]"), "{dbg}");
    for (creds, key) in [
        (Credentials::api_key("k"), "api_key"),
        (Credentials::personal_api_key("k"), "personal_api_key"),
        (Credentials::token("k"), "token"),
    ] {
        assert_eq!(serde_json::to_value(creds).unwrap(), json!({ key: "k" }));
    }
}

#[tokio::test]
async fn sources_default_to_the_only_integration_and_list_choices_when_ambiguous() {
    let fx = fixture();
    let source = fx["responses"]["source"].clone();
    let srv = MockServer::start(move |r| match r.path() {
        "/v1/datasets/one/sources" => Reply::json(201, source.clone()),
        "/v1/datasets/many/sources" => problem_with(
            422,
            "integration_ambiguous",
            json!({"integrations": ["langfuse", "langfuse-2"]}),
        ),
        _ => Reply::problem(422, "integration_required", "connect langfuse first"),
    });
    let c = client(&srv.url);

    // One integration of the provider: nothing names it, the server picks it.
    c.sources()
        .create("one", &SourceProvider::langfuse(), None)
        .await
        .unwrap();
    assert_eq!(
        srv.last("POST", "/v1/datasets/one/sources").unwrap().json(),
        json!({"provider": {"kind": "langfuse"}})
    );

    let e = c
        .sources()
        .create("many", &SourceProvider::langfuse(), None)
        .await
        .unwrap_err();
    assert!(matches!(e, Error::Validation(_)), "{:?}", e);
    assert_eq!(e.code(), "integration_ambiguous");
    assert_eq!(
        e.integration_choices().unwrap(),
        vec!["langfuse".to_string(), "langfuse-2".to_string()]
    );

    let e = c
        .sources()
        .create("none", &SourceProvider::langsmith(), None)
        .await
        .unwrap_err();
    assert_eq!(e.code(), "integration_required");
    assert!(e.integration_choices().is_none());

    // Neither an integration nor a kind is refused before any request.
    let before = srv.requests().len();
    let e = c
        .sources()
        .create("one", &SourceProvider::default(), None)
        .await
        .unwrap_err();
    assert_eq!(e.code(), "invalid_input");
    assert_eq!(srv.requests().len(), before);
}

#[test]
fn providers_serialise_names_projects_and_filters() {
    let p = SourceProvider::braintrust()
        .integration(Integration::named("bt"))
        .project("support-bot");
    assert_eq!(
        serde_json::to_value(&p).unwrap(),
        json!({"kind": "braintrust", "integration": "bt", "project": "support-bot"})
    );
    assert_eq!(
        serde_json::to_value(SourceProvider::from_integration("lf").filter("has_feedback", true))
            .unwrap(),
        json!({"integration": "lf", "filters": {"has_feedback": true}})
    );
    let names = [
        SourceProvider::langfuse(),
        SourceProvider::langsmith(),
        SourceProvider::posthog(),
        SourceProvider::gradiated(),
    ]
    .map(|p| p.kind);
    assert_eq!(names, ["langfuse", "langsmith", "posthog", "gradiated"]);
    assert_eq!(
        serde_json::to_value(SourceProvider::langsmith().integration("ls")).unwrap(),
        json!({"kind": "langsmith", "integration": "ls"})
    );
    assert_eq!(
        serde_json::to_value(
            SourceProvider::posthog()
                .integration(String::from("ph"))
                .filter("event", "$ai_generation")
        )
        .unwrap()["filters"],
        json!({"event": "$ai_generation"})
    );
    let g = SourceProvider::gradiated()
        .models(["a/m"])
        .tasks(["support"])
        .versions(["v1"])
        .versions(Vec::<String>::new());
    assert_eq!(
        serde_json::to_value(g).unwrap(),
        json!({"kind": "gradiated", "filters": {"models": ["a/m"], "tasks": ["support"], "versions": ["v1"]}})
    );
}

#[tokio::test]
async fn sources_create_list_sync_remove() {
    let fx = fixture();
    let source = fx["responses"]["source"].clone();
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/datasets/support-prod/sources") => Reply::json(201, source.clone()),
        ("GET", "/v1/sources/src_01J9X") => Reply::json(200, source.clone()),
        ("GET", "/v1/sources") => {
            Reply::json(200, json!({"data": [source.clone()], "next_cursor": null}))
        }
        ("POST", "/v1/sources/src_01J9X/sync") => Reply::json(202, job()),
        ("DELETE", "/v1/sources/src_01J9X") => Reply::bytes(204, vec![], vec![]),
        ("POST", "/v1/datasets/d/sources") => Reply::problem(
            422,
            "source_provider_unsupported",
            "grad can't sync from 'helicone'.",
        ),
        _ => Reply::problem(501, "source_unavailable", "Cloud only."),
    });
    let c = client(&srv.url);

    let provider =
        SourceProvider::from_integration("langfuse-prod").filter("tags", json!(["prod"]));
    let s = c
        .datasets()
        .add_source("support-prod", &provider, Some("*/15 * * * *"))
        .await
        .unwrap();
    assert_eq!(
        (s.id.as_str(), s.provider.kind.as_str()),
        ("src_01J9X", "langfuse")
    );
    assert_eq!(s.provider.integration.as_deref(), Some("langfuse-prod"));
    assert_eq!(
        s.last_sync.as_ref().unwrap().status,
        ImportStatus::Completed
    );
    assert_eq!(
        srv.last("POST", "/v1/datasets/support-prod/sources")
            .unwrap()
            .json(),
        json!({"provider": {"integration": "langfuse-prod", "filters": {"tags": ["prod"]}},
               "schedule": "*/15 * * * *"})
    );

    assert_eq!(c.sources().get("src_01J9X").await.unwrap(), s);
    assert_eq!(
        c.datasets().sources("support-prod").await.unwrap(),
        vec![s.clone()]
    );
    assert!(srv
        .last("GET", "/v1/sources")
        .unwrap()
        .query()
        .contains("dataset=support-prod"));
    assert_eq!(c.sources().list_all(None).await.unwrap().len(), 1);
    assert_eq!(
        c.sources()
            .list(None, &ListParams::default())
            .await
            .unwrap()
            .data
            .len(),
        1
    );

    let j = c.sources().sync("src_01J9X", false).await.unwrap();
    assert_eq!(j.id, "imp_7c1d");
    assert_eq!(
        srv.last("POST", "/v1/sources/src_01J9X/sync")
            .unwrap()
            .json(),
        json!({"full": false})
    );
    c.sources().delete("src_01J9X").await.unwrap();
    assert_eq!(srv.count("DELETE", "/v1/sources/src_01J9X"), 1);

    let e = c
        .sources()
        .create("d", &SourceProvider::new("helicone"), None)
        .await
        .unwrap_err();
    assert!(matches!(e, Error::Validation(_)), "{:?}", e);
    assert_eq!(e.code(), "source_provider_unsupported");
    let e = c
        .sources()
        .create("c", &SourceProvider::gradiated(), None)
        .await
        .unwrap_err();
    assert!(matches!(e, Error::FeatureUnavailable(_)), "{:?}", e);
    assert!(c.sources().sync("", true).await.is_err());
    assert!(c.sources().delete("..").await.is_err());
}

#[tokio::test]
async fn repair_replay_and_inspect_feedback_version() {
    let responses = fixture()["responses"].clone();
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/integrations/langfuse-prod") => {
            Reply::json(200, responses["integration"].clone())
        }
        ("POST", "/v1/datasets/support-prod/sources") => {
            Reply::json(201, responses["source"].clone())
        }
        ("POST", "/v1/sources/src_01J9X/sync") => {
            let mut j = job();
            j["sync_request"] = json!({"disposition": "queued", "retry_after_seconds": null});
            Reply::json(202, j)
        }
        ("GET", "/v1/imports/imp_7c1d") => Reply::json(
            200,
            json!({
                "id": "imp_7c1d", "dataset": "support-prod", "status": "completed", "dataset_version": 3,
                "sync": {"updated_rows": 1}
            }),
        ),
        ("GET", "/v1/datasets/support-prod") => {
            Reply::json(200, json!({"name": "support-prod", "ready_version": 3}))
        }
        ("GET", "/v1/datasets/support-prod/versions") => Reply::json(
            200,
            json!({"data": [
            {"version": 3, "state": "ready", "kind": "sync", "counts": {"updated_rows": 1}}
        ], "next_cursor": null}),
        ),
        ("GET", "/v1/datasets/support-prod/records") => Reply::json(
            200,
            json!({"data": [
            {"id": "trace-1", "raw": {"mapper_version": 1}}
        ], "version": 3, "total": 1}),
        ),
        _ => Reply::problem(404, "not_found", "nope"),
    });
    let c = client(&srv.url);
    let integration = c.integrations().get("langfuse-prod").await.unwrap();
    let source = c
        .datasets()
        .add_source(
            "support-prod",
            &SourceProvider::from_integration(integration),
            None,
        )
        .await
        .unwrap();
    let from = "2026-12-01T10:00:00Z";
    let to = "2026-12-01T11:00:00Z";
    let j = c
        .sources()
        .sync_with(
            &source.id,
            &SourceSyncOptions {
                range: Some((from.into(), to.into())),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        j.sync_request.unwrap().disposition,
        SourceSyncInvocationDisposition::Queued
    );
    let done = c
        .imports()
        .wait(&j.id, &WaitOptions::default())
        .await
        .unwrap();
    assert_eq!(done.sync.unwrap().updated_rows, 1);
    let path = "/v1/sources/src_01J9X/sync";
    assert_eq!(
        srv.last("POST", path).unwrap().json(),
        json!({"from": from, "to": to, "full": false})
    );
    let versions = c
        .datasets()
        .versions("support-prod", &ListParams::default())
        .await
        .unwrap();
    assert_eq!(
        versions.data[0].counts.as_ref().unwrap().updated_rows,
        Some(1)
    );
    let record = c
        .datasets()
        .record("support-prod", "trace-1", Some(3), true)
        .await
        .unwrap();
    assert_eq!(record.data[0].raw.as_ref().unwrap()["mapper_version"], 1);
    let request = srv
        .last("GET", "/v1/datasets/support-prod/records")
        .unwrap();
    for pair in ["id=trace-1", "version=3", "include_raw=true", "limit=1"] {
        assert!(request.query().contains(pair));
    }
    c.sources()
        .sync_with(
            &source.id,
            &SourceSyncOptions {
                replay: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        srv.last("POST", path).unwrap().json(),
        json!({"full": false, "replay": true})
    );
}

#[tokio::test]
async fn source_pagers_stop_on_a_repeated_cursor() {
    let srv = MockServer::start(|r| match r.path() {
        "/v1/sources" | "/v1/integrations" => Reply::json(
            200,
            json!({"data": [{"id": "src_1", "name": "a"}], "next_cursor": "same"}),
        ),
        _ => Reply::problem(404, "nf", "nf"),
    });
    let c = client(&srv.url);
    for e in [
        c.sources().list_all(Some("d")).await.unwrap_err(),
        c.integrations().list_all(None).await.unwrap_err(),
    ] {
        assert_eq!(e.code(), "pagination_loop", "{:?}", e);
    }
    assert_eq!(srv.requests().len(), 4);
}

#[tokio::test]
async fn from_hf_sends_the_integration_name_only() {
    let srv = MockServer::start(|_| Reply::json(202, job()));
    let c = client(&srv.url);
    let source = ImportSource {
        kind: ImportSourceKind::Hf,
        repo: Some("org/gated".into()),
        integration: Some(Integration::named("hf").integration_name()),
        ..Default::default()
    };
    c.datasets().from_hf("gated", source, None).await.unwrap();
    let sent = srv
        .last("POST", "/v1/datasets/gated/imports")
        .unwrap()
        .json();
    assert_eq!(sent["source"]["integration"], json!("hf"));
    assert_eq!(sent["source"]["repo"], json!("org/gated"));

    // Without one, nothing is sent: the server uses the only huggingface integration, or
    // public access.
    let public = ImportSource {
        kind: ImportSourceKind::Hf,
        repo: Some("org/public".into()),
        ..Default::default()
    };
    c.datasets().from_hf("public", public, None).await.unwrap();
    let sent = srv
        .last("POST", "/v1/datasets/public/imports")
        .unwrap()
        .json();
    assert!(sent["source"].get("integration").is_none(), "{sent}");
}

#[tokio::test]
async fn usage_list_all_keeps_filters_on_every_page_and_summary_decodes() {
    let fx = fixture();
    let page = fx["responses"]["usage_page"].clone();
    let summary = fx["responses"]["usage_summary"].clone();
    let srv = MockServer::start(move |r| match r.path() {
        "/v1/usage/summary" => Reply::json(200, summary.clone()),
        _ if r.query().contains("cursor=c1") => {
            Reply::json(200, json!({"data": [], "next_cursor": null}))
        }
        _ => {
            let mut p = page.clone();
            p["next_cursor"] = json!("c1");
            Reply::json(200, p)
        }
    });
    let c = client(&srv.url);
    let since = std::time::UNIX_EPOCH + Duration::from_secs(1_793_491_200);
    let q = UsageQuery::new()
        .from(since)
        .eval("eval_1")
        .kind(UsageKind::Eval)
        .limit(3)
        .cursor("ignored");
    let rows = c.usage().list_all(&q).await.unwrap();
    assert_eq!(rows[0].kind, UsageKind::Training);
    let queries: Vec<String> = srv
        .requests()
        .iter()
        .map(|r| r.query().to_string())
        .collect();
    let want = "from=2026-11-01T00%3A00%3A00Z&eval_id=eval_1&kind=eval&limit=200";
    assert_eq!(queries, [want.to_string(), format!("{want}&cursor=c1")]);

    let s = c
        .usage()
        .summary(&UsageSummaryQuery::new().group_by(UsageGroupBy::Day))
        .await
        .unwrap();
    assert_eq!(s.top_runs[0].name.as_deref(), Some("support-sft"));
    assert_eq!(s.group_by, Some(UsageGroupBy::Model));
    assert_eq!(srv.requests().last().unwrap().query(), "group_by=day");
}
