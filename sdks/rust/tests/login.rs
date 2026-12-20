#![cfg(unix)]
mod support;
use grad::Client;
use serde_json::json;
use std::{
    env, fs,
    sync::{Arc, Mutex},
};
use support::mock::{MockServer, Reply};

#[tokio::test]
async fn renews_sdk_grant_before_expiry_and_once_on_401() {
    // This test binary has one test because it owns the process environment.
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();
    let server = MockServer::start(move |r| {
        let auth = r.header("authorization").unwrap_or_default();
        record.lock().unwrap().push(auth.to_owned());
        Reply::json(
            if auth == "Bearer grada_rejected" {
                401
            } else {
                200
            },
            json!({"data":[]}),
        )
    });
    let home = env::temp_dir().join(format!("grad-login-{}", std::process::id()));
    fs::create_dir_all(home.join("gradiated")).unwrap();
    let config = json!({"default_profile":"work","profiles":{"work":{"base_url":server.url,"oauth_session_id":"fixture-session"}}});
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
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../spec/fixtures/auth/cli:/bin:/usr/bin"
        ),
    );
    let cli = Client::builder().without_sdk_login().build().unwrap();
    // The local server permits anonymous requests. The CLI must not spawn itself.
    cli.models().list().await.unwrap();
    assert_eq!(seen.lock().unwrap().pop().as_deref(), Some(""));
    assert!(!home.join("exchange").exists());
    let client = Client::new();
    for _ in 0..3 {
        client.models().list().await.unwrap();
    }
    Client::new()
        .with_api_key("grad_key")
        .models()
        .list()
        .await
        .unwrap();
    let err = Client::new().models().list().await.unwrap_err();
    assert!(err.to_string().contains("GRADIATED_API_KEY"));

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
    fs::remove_dir_all(home).unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        [
            "Bearer grada_short",
            "Bearer grada_rejected",
            "Bearer grada_current",
            "Bearer grada_current",
            "Bearer grad_key",
            "Bearer grada_rotated"
        ]
    );
}
