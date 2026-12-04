#![cfg(feature = "verify")]
//! spec/fixtures/auth, shipped in vectors/auth: every case.

use std::path::PathBuf;

use gradiated_auth::{
    classify_token, parse_bearer, redact_credentials, Bearer, Expected, Jwks, KeySet, Verifier,
    VerifyError,
};
use serde_json::{json, Value};

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn load(file: &str) -> Value {
    let text = std::fs::read_to_string(crate_dir().join("vectors/auth").join(file)).unwrap();
    serde_json::from_str(&text).unwrap()
}

#[test]
fn the_shipped_vectors_match_spec_fixtures_auth() {
    let spec = crate_dir().join("../../spec/fixtures/auth");
    if !spec.exists() {
        // A published crate has no repository around it.
        return;
    }
    let mut shipped: Vec<_> = std::fs::read_dir(crate_dir().join("vectors/auth"))
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    shipped.sort();
    let mut source: Vec<_> = std::fs::read_dir(&spec)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .filter(|n| n.to_string_lossy().ends_with(".json"))
        .collect();
    source.sort();
    assert_eq!(
        shipped, source,
        "run: cp spec/fixtures/auth/*.json auth/rust/vectors/auth/"
    );
    for name in source {
        assert_eq!(
            std::fs::read(crate_dir().join("vectors/auth").join(&name)).unwrap(),
            std::fs::read(spec.join(&name)).unwrap(),
            "{name:?} differs from spec/fixtures/auth: copy it again"
        );
    }
}

#[tokio::test]
async fn token_vectors() {
    let jwks = load("jwks.json");
    let tokens = load("tokens.json");
    assert_eq!(tokens["version"], 1);
    let set = KeySet::parse(serde_json::to_string(&jwks["trusted"]).unwrap().as_bytes()).unwrap();
    let keys = Jwks::with_key_set(set);
    let cases = tokens["cases"].as_array().unwrap();
    assert!(cases.len() > 50);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let audience = tokens["audiences"][case["audience"].as_str().unwrap()]
            .as_str()
            .unwrap();
        let mut expected = Expected::new(tokens["issuer"].as_str().unwrap(), audience);
        expected.skew_seconds = tokens["skew_seconds"].as_i64().unwrap();
        expected.max_lifetime_seconds = tokens["max_lifetime_seconds"].as_i64().unwrap();
        let verifier = Verifier::new(keys.clone(), expected);
        let token = case["token"].as_str().unwrap();
        let outcome = verifier.verify(token, case["now"].as_i64().unwrap()).await;

        if case["expect"]["valid"] == true {
            let principal = outcome.unwrap_or_else(|e| panic!("{name}: {e}"));
            let got = json!({
                "kind": if principal.is_user() { "user" } else { "service" },
                "sub": principal.subject.sub(),
                "ws": principal.ws.map(|u| u.hyphenated().to_string()),
                "org": principal.org.map(|u| u.hyphenated().to_string()),
                "scopes": principal.scopes,
                "client_id": principal.client_id,
                "act": principal.act.map(|sub| json!({ "sub": sub })),
                "jti": principal.jti,
                "iat": principal.iat,
                "exp": principal.exp,
            });
            assert_eq!(got, case["expect"]["principal"], "{name}");
        } else {
            let error = outcome.err().unwrap_or_else(|| panic!("{name}: accepted"));
            let VerifyError::Invalid(reason) = error else {
                panic!("{name}: {error}");
            };
            assert_eq!(reason.as_str(), case["expect"]["reason"], "{name}");
            // Display and Debug never carry token text.
            let secret = token.get(6..30).unwrap_or_default();
            if !secret.is_empty() {
                assert!(!error.to_string().contains(secret), "{name}");
                assert!(!format!("{error:?}").contains(secret), "{name}");
            }
            assert!(error.diagnostic_code().starts_with("token_"));
        }
    }
}

#[test]
fn bearer_vectors() {
    let bearer = load("bearer.json");
    for case in bearer["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let headers = case["headers"].as_object().unwrap();
        let values = |wanted: &str| -> Vec<&[u8]> {
            headers
                .iter()
                .filter(|(k, _)| k.eq_ignore_ascii_case(wanted))
                .flat_map(|(_, v)| match v {
                    Value::Array(all) => {
                        all.iter().map(|v| v.as_str().unwrap().as_bytes()).collect()
                    }
                    v => vec![v.as_str().unwrap().as_bytes()],
                })
                .collect()
        };
        let (a, k, g) = (
            values("authorization"),
            values("x-api-key"),
            values("x-gradiated-api-key"),
        );
        let got = match parse_bearer(&a, &k, &g) {
            Bearer::Token(t) => json!({ "kind": t.kind.as_str(), "secret": t.secret }),
            Bearer::None => json!({ "kind": "none" }),
            Bearer::Invalid(e) => json!({ "kind": "invalid", "reason": e.as_str() }),
        };
        assert_eq!(got, case["expect"], "{name}");
    }
}

#[test]
fn classify_vectors() {
    let bearer = load("bearer.json");
    let cases = bearer["classify"].as_array().unwrap();
    assert!(cases.len() > 15);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let got = match classify_token(case["token"].as_str().unwrap()) {
            Ok(t) => json!({ "kind": t.kind.as_str(), "secret": t.secret }),
            Err(e) => json!({ "kind": "invalid", "reason": e.as_str() }),
        };
        assert_eq!(got, case["expect"], "{name}");
    }
}

#[test]
fn jwks_document_vectors() {
    let jwks = load("jwks.json");
    for case in jwks["documents"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let parsed = KeySet::parse(serde_json::to_string(&case["document"]).unwrap().as_bytes());
        match (&case["expect"]["kids"], parsed) {
            (Value::Array(kids), Ok(set)) => {
                assert_eq!(set.len(), kids.len(), "{name}");
                for kid in kids {
                    assert!(set.get(kid.as_str().unwrap()).is_some(), "{name}: {kid}");
                }
            }
            (Value::Null, Err(error)) => {
                let code = error.diagnostic_code().trim_start_matches("jwks_");
                assert_eq!(code, case["expect"]["error"].as_str().unwrap(), "{name}");
            }
            (want, got) => panic!("{name}: want {want}, got {got:?}"),
        }
    }
}

#[test]
fn redaction_runs_in_linear_time() {
    let redaction = load("redaction.json");
    for case in redaction["timing"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let repeat = case["repeat"].as_str().unwrap();
        let bytes = case["bytes"].as_u64().unwrap() as usize;
        let text = repeat.repeat(bytes / repeat.len() + 1);
        let time = |input: &str| {
            let started = std::time::Instant::now();
            assert!(!redact_credentials(input).is_empty());
            started.elapsed()
        };
        let quarter = time(&text[..text.len() / 4]);
        let whole = time(&text);
        // Linear: four times the text takes about four times as long (a
        // quadratic scan takes sixteen), in any build.
        assert!(
            whole < (quarter * 8).max(std::time::Duration::from_millis(5)),
            "{name}: {quarter:?} then {whole:?}"
        );
        // The absolute bound in an optimized build (CI runs this test with --release).
        if !cfg!(debug_assertions) {
            let max = std::time::Duration::from_millis(case["max_ms"].as_u64().unwrap());
            assert!(whole < max, "{name}: {whole:?}");
        }
    }
}

#[test]
fn redaction_vectors() {
    let redaction = load("redaction.json");
    for case in redaction["cases"].as_array().unwrap() {
        assert_eq!(
            redact_credentials(case["text"].as_str().unwrap()),
            case["expect"].as_str().unwrap(),
            "{}",
            case["name"]
        );
    }
}
