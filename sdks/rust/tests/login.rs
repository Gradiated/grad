#![cfg(unix)]
mod support;
use grad::Client;
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{
    env, fs,
    os::unix::fs::PermissionsExt,
    sync::{Arc, Mutex},
};
use support::mock::{MockServer, Reply};

#[tokio::test]
async fn renews_sdk_grant_before_expiry_and_once_on_401() {
    // This test binary has one test because it owns the process environment.
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();
    let redirect = Arc::new(AtomicBool::new(false));
    let redirect_next = redirect.clone();
    let server = MockServer::start(move |r| {
        if redirect_next.swap(false, Ordering::Relaxed) {
            return Reply::json(302, json!({}))
                .with_header("Location", "/api/v1/credentials/current");
        }
        let auth = r.header("authorization").unwrap_or_default();
        if r.path() == "/v1/runs/cached" {
            assert_eq!(auth, "Bearer grada_near");
            return Reply::json(200, json!({"id":"cached","status":"running"}));
        }
        if r.path() == "/v1/runs/revoked" {
            return Reply::problem(401, "unauthorized", "revoked");
        }
        if r.path() == "/v1/runs/run_retry" {
            assert_eq!(auth, "Bearer grada_retry");
            return Reply::json(200, json!({"id":"run_retry","status":"completed"}));
        }
        if r.path() == "/v1/artifact-imports/imp_1" {
            return Reply::json(
                200,
                json!({"id":"imp_1","status":"completed","artifact_id":"art_1"}),
            );
        }
        if r.path() == "/v1/artifacts/art_1" {
            if auth == "Bearer grada_retry" {
                return Reply::problem(401, "unauthorized", "expired");
            }
            assert_eq!(auth, "Bearer grada_recovered");
            return Reply::json(200, json!({"id":"art_1","name":"model","version":"1"}));
        }
        record.lock().unwrap().push(auth.to_owned());
        Reply::json(
            if matches!(
                auth,
                "Bearer grada_rejected"
                    | "Bearer grada_repeated"
                    | "Bearer grada_revoked"
                    | "Bearer grada_first"
                    | "Bearer grada_second"
            ) {
                401
            } else {
                200
            },
            json!({"data":[]}),
        )
    });
    let home = env::temp_dir().join(format!("grad-login-{}", std::process::id()));
    fs::create_dir_all(home.join("gradiated")).unwrap();
    let config = json!({"default_profile":"work","profiles":{"work":{"base_url":server.url,"oauth_session_id":" fixture-session "}}});
    fs::write(home.join("gradiated/config.json"), config.to_string()).unwrap();
    for var in [
        "GRADIATED_API_KEY",
        "GRAD_API_KEY",
        "GRADIATED_BASE_URL",
        "GRADIATED_PROFILE",
    ] {
        env::remove_var(var);
    }
    env::set_var("XDG_CONFIG_HOME", &home);
    env::set_var("TEST_GRAD_URL", &server.url);
    env::set_var(
        "PATH",
        format!(
            "{}:/bin:/usr/bin",
            fs::canonicalize("../../spec/fixtures/auth/cli")
                .unwrap()
                .display()
        ),
    );
    let cli = Client::builder().without_sdk_login().build().unwrap();
    // The local server permits anonymous requests. The CLI must not spawn itself.
    cli.models().list().await.unwrap();
    assert_eq!(seen.lock().unwrap().pop().as_deref(), Some(""));
    assert!(!home.join("exchange").exists());
    let state = home.join("exchange");
    let alias = home.join("alias.json");
    std::os::unix::fs::symlink(home.join("gradiated/config.json"), &alias).unwrap();
    let client = Client::builder().config_path(alias).build().unwrap();
    let err = client
        .deploy("example", Default::default())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("GRADIATED_API_KEY"));
    for (name, options) in [
        (
            "acme/model",
            grad::RouterOptions::new("a").candidates(["a", "b"]),
        ),
        ("model", grad::RouterOptions::new("a")),
        ("model", grad::RouterOptions::default()),
    ] {
        let router = client.router::<String>(name, options).unwrap();
        for strict in [false, true] {
            let error = router
                .select(
                    &[json!({"role": "user", "content": "hello"})],
                    grad::SelectOptions {
                        strict,
                        ..Default::default()
                    },
                )
                .await
                .unwrap_err();
            assert!(
                matches!(error, grad::Error::Config(ref message) if message.contains("GRADIATED_API_KEY"))
            );
        }
    }
    let model = client.model("acme/model").unwrap();
    let err = model.versions().await.unwrap_err();
    assert!(err.to_string().contains("GRADIATED_API_KEY"));
    assert!(!state.exists());
    assert!(seen.lock().unwrap().is_empty());
    fs::write(&state, "guard").unwrap();
    for _ in 0..3 {
        client.models().list().await.unwrap();
    }
    redirect.store(true, Ordering::Relaxed);
    let err = client.models().list().await.unwrap_err();
    assert!(err.to_string().contains("GRADIATED_API_KEY"));
    assert_eq!(server.count("GET", "/api/v1/credentials/current"), 0);
    Client::new()
        .with_api_key("grad_key")
        .models()
        .list()
        .await
        .unwrap();
    let err = Client::new().models().list().await.unwrap_err();
    assert!(err.to_string().contains("grad login"));
    assert!(err.to_string().contains("grad --version"));
    assert!(err.to_string().contains("upgrade"));

    for (initial, failure) in [
        ("early", "invalid"),
        ("early", "denied"),
        ("last", "outage"),
    ] {
        fs::write(&state, initial).unwrap();
        let login = Client::new();
        login.models().list().await.unwrap();
        fs::write(&state, failure).unwrap();
        if initial == "early" {
            login.models().list().await.unwrap();
            // The grant is usable only until the background refusal arrives.
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while login.models().list().await.is_ok() {
                    assert_eq!(
                        seen.lock().unwrap().pop().as_deref(),
                        Some("Bearer grada_near")
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap();
        } else {
            assert!(login.models().list().await.is_err());
        }
        fs::write(&state, "outage").unwrap();
        assert!(login.models().list().await.is_err());
    }

    fs::write(&state, "early").unwrap();
    let proactive = Client::new();
    proactive.models().list().await.unwrap();
    fs::write(&state, "pause").unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        proactive.models().list().await.unwrap();
        while !home.join("exchange.started").exists() {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        proactive.models().list().await.unwrap();
        fs::write(home.join("exchange.continue"), "").unwrap();
        while seen.lock().unwrap().last().unwrap() != "Bearer grada_rotated" {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            proactive.models().list().await.unwrap();
            let mut observed = seen.lock().unwrap();
            if observed.last().unwrap() == "Bearer grada_near" {
                observed.pop();
            }
        }
    })
    .await
    .unwrap();
    fs::remove_file(home.join("exchange.started")).unwrap();
    fs::remove_file(home.join("exchange.continue")).unwrap();

    fs::write(&state, "reject-early").unwrap();
    let rejected = Client::new();
    assert!(rejected.models().list().await.is_err());
    assert!(rejected.models().list().await.is_err());

    // An issuer may return the same long-lived grant during forced renewal.
    fs::write(&state, "repeat").unwrap();
    let repeated = Client::new();
    assert_eq!(repeated.models().list().await.unwrap_err().status(), 401);
    fs::write(&state, "outage").unwrap();
    let error = repeated.models().list().await.unwrap_err();
    assert!(matches!(error, grad::Error::LoginUnavailable));
    assert!(error.is_transient());

    fs::write(&state, "double").unwrap();
    let twice = Client::new();
    assert!(twice.models().list().await.is_err());
    let error = twice.models().list().await.unwrap_err();
    assert!(error.to_string().contains("grad login"));

    fs::write(home.join("exchange"), "pause").unwrap();
    let renewing = Client::new();
    let caller = renewing.clone();
    let request = tokio::spawn(async move { caller.models().list().await });
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while !home.join("exchange.started").exists() {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    request.abort();
    assert!(request.await.unwrap_err().is_cancelled());
    fs::write(home.join("exchange.continue"), "").unwrap();
    // Leave the original current-thread runtime idle while a different one
    // waits for the same grant. The exchange must keep making progress.
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(5), renewing.models().list())
                    .await
                    .expect("renewal stalled on the cancelled caller's runtime")
                    .unwrap();
            });
    })
    .join()
    .unwrap();
    assert_eq!(
        fs::read_to_string(home.join("exchange")).unwrap().trim(),
        "rotated"
    );
    // A failed exchange belongs to all concurrent callers. Only a later
    // request should start the next exchange, still ignoring both env keys.
    let helper = home.join("grad");
    fs::write(
        &helper,
        r#"#!/bin/sh
[ -z "$GRADIATED_API_KEY" ] && [ -z "$GRAD_API_KEY" ] || exit 1
if [ -n "$TEST_GRAD_LIBRARY_PATH" ]; then
    [ "$LD_LIBRARY_PATH" = "$TEST_GRAD_LIBRARY_PATH" ] && [ -z "${LD_PRELOAD+x}" ] || exit 1
fi
[ "$(dd bs=1 count=1 2>/dev/null)" = '?' ] || exit 1
printf '+'
[ "$(cat)" = '!' ] || exit 1
if [ -f "$XDG_CONFIG_HOME/renewals" ]; then
    if [ ! -s "$XDG_CONFIG_HOME/renewals" ]; then
        echo issued >> "$XDG_CONFIG_HOME/renewals"
        echo '{"access_token":"grada_near","expires_in":25}'
        exit 0
    fi
    echo outage >> "$XDG_CONFIG_HOME/renewals"
    exit 6
fi
if [ -f "$XDG_CONFIG_HOME/outage" ]; then
    rm "$XDG_CONFIG_HOME/outage"
    exit 6
fi
if [ ! -f "$XDG_CONFIG_HOME/attempted" ]; then
    touch "$XDG_CONFIG_HOME/attempted"
    sleep 0.2
    exit 1
fi
if [ -f "$XDG_CONFIG_HOME/recover" ]; then
    echo '{"access_token":"grada_recovered","expires_in":300}'
else
    echo '{"access_token":"grada_retry","expires_in":300}'
fi
"#,
    )
    .unwrap();
    fs::set_permissions(&helper, fs::Permissions::from_mode(0o700)).unwrap();
    env::set_var("PATH", format!("{}:/bin:/usr/bin", home.display()));
    env::set_var("GRADIATED_API_KEY", "ignored");
    env::set_var("GRAD_API_KEY", "ignored");
    #[cfg(target_os = "linux")]
    {
        let lib = home.join("lib");
        fs::create_dir(&lib).unwrap();
        env::set_var("TEST_GRAD_LIBRARY_PATH", lib.canonicalize().unwrap());
        env::set_var(
            "LD_LIBRARY_PATH",
            env::join_paths([env::current_dir().unwrap(), lib]).unwrap(),
        );
        env::set_var("LD_PRELOAD", "");
    }
    let isolated = Client::builder().ignore_env(true).build().unwrap();
    let models = isolated.models();
    let (first, second) = tokio::join!(models.list(), models.list());
    assert!(!first.unwrap_err().is_transient());
    assert!(!second.unwrap_err().is_transient());
    models.list().await.unwrap();

    fs::write(home.join("outage"), "").unwrap();
    let wait = grad::WaitOptions {
        interval: std::time::Duration::from_millis(5),
        timeout: Some(std::time::Duration::from_secs(5)),
        max_transient_errors: 1,
        ..Default::default()
    };
    let polling = Client::builder().ignore_env(true).build().unwrap();
    let run = polling.runs().wait("run_retry", &wait).await.unwrap();
    assert_eq!(run.id, "run_retry");
    assert_eq!(server.count("GET", "/v1/runs/run_retry"), 1);

    fs::write(home.join("outage"), "").unwrap();
    fs::write(home.join("recover"), "").unwrap();
    let artifact = polling
        .artifacts()
        .wait_import("imp_1", &wait)
        .await
        .unwrap();
    assert_eq!(artifact.id, "art_1");
    assert_eq!(server.count("GET", "/v1/artifact-imports/imp_1"), 1);
    assert_eq!(server.count("GET", "/v1/artifacts/art_1"), 2);

    let renewals = home.join("renewals");
    fs::write(&renewals, "").unwrap();
    let cached = Client::builder().ignore_env(true).build().unwrap();
    cached.runs().get("cached").await.unwrap();
    cached.runs().get("cached").await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(3), async {
        while !fs::read_to_string(&renewals).unwrap().contains("outage") {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    for _ in 0..3 {
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        cached.runs().get("cached").await.unwrap();
    }
    assert_eq!(fs::read_to_string(&renewals).unwrap(), "issued\noutage\n");
    // A 401 bypasses the cooldown and must wait for another exchange.
    assert!(matches!(
        cached.runs().get("revoked").await,
        Err(grad::Error::LoginUnavailable)
    ));
    assert_eq!(
        fs::read_to_string(&renewals).unwrap(),
        "issued\noutage\noutage\n"
    );

    fs::remove_dir_all(home).unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        [
            "Bearer grada_short",
            "Bearer grada_rejected",
            "Bearer grada_current",
            "Bearer grada_current",
            "Bearer grad_key",
            "Bearer grada_near",
            "Bearer grada_near",
            "Bearer grada_near",
            "Bearer grada_near",
            "Bearer grada_expiring",
            "Bearer grada_near",
            "Bearer grada_near",
            "Bearer grada_near",
            "Bearer grada_rotated",
            "Bearer grada_revoked",
            "Bearer grada_repeated",
            "Bearer grada_first",
            "Bearer grada_second",
            "Bearer grada_rotated",
            "Bearer grada_retry"
        ]
    );
}
