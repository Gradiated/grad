//! Private OAuth client for `auth.gradiated.svc`: member delegations
//! (`models:read`, `models:deploy`, `playground:issue`, `keys:manage`) and
//! service `client_credentials` grants.
use super::{
    base,
    transport::{request_token, Assertion, ACCESS_TYPE},
    ServerError,
};
use crate::error::{Problem, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use reqwest::Client;
use serde_json::Value;
use std::{
    collections::HashMap,
    env,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::Duration,
};

const PRIVATE_ENDPOINT: &str = "https://auth.gradiated.svc:3445/api/auth/oauth2/token";

pub(super) const PRODUCT_AUDIENCE: &str = "https://api.gradiated.com/api/auth/oauth2/token";
pub(super) const PRIVATE_AUDIENCE: &str = "https://auth.gradiated.svc/api/auth/oauth2/token";

// A destination check before sending the projection. TokenReview remains
// responsible for authenticating the assertion at the issuer.
pub(super) fn projection_allowed(token: &str, expected: Option<&str>) -> bool {
    let token = token.trim();
    if token.is_empty() {
        return false;
    }
    // Product-only test endpoints may accept opaque assertions. A JWT must
    // always identify one audience, including during rollback.
    let mut parts = token.split('.');
    let (Some(header), Some(payload), Some(signature), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return expected.is_none();
    };
    // Also inspect padded payloads on rollback. Paired Kubernetes
    // projections must use the unpadded JWT encoding.
    let encoded = if expected.is_none() {
        payload.trim_end_matches('=')
    } else {
        payload
    };
    let Some(payload) = URL_SAFE_NO_PAD
        .decode(encoded)
        .ok()
        .filter(|bytes| bytes.trim_ascii_start().starts_with(b"{"))
    else {
        return expected.is_none();
    };
    if header.is_empty() || signature.is_empty() {
        return false;
    }
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Audience {
        Single(String),
        List(Vec<String>),
    }
    #[derive(serde::Deserialize)]
    struct Projection {
        aud: Audience,
    }
    let Ok(claims) = serde_json::from_slice::<Projection>(&payload) else {
        return false;
    };
    let audience = match &claims.aud {
        Audience::Single(aud) => aud,
        Audience::List(list) => {
            let [aud] = list.as_slice() else { return false };
            aud
        }
    };
    match expected {
        Some(aud) => audience == aud,
        None => product_audience_allowed(audience),
    }
}

// Check the authority as text before interpreting any port. A malformed port
// must never turn a reserved service name into an opaque audience. Helm and
// Grad exercise this contract against the same product-audiences fixture.
fn product_audience_allowed(raw: &str) -> bool {
    use regex::Regex;
    use std::sync::LazyLock;

    static SCHEME: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[A-Za-z][A-Za-z0-9+.-]*:").unwrap());
    static SPECIAL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)^(https?|wss?|ftp):").unwrap());
    static LITERAL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)^([a-z0-9._-]+|\[[0-9a-f:.]+\])(:[0-9]*)?$").unwrap());

    let value = raw.trim();
    if value.is_empty() || value != raw || raw.chars().any(char::is_control) || raw.contains('\\') {
        return false;
    }
    let scheme = SCHEME.find(value);
    let rest = scheme.map_or(value, |m| &value[m.end()..]);
    let hierarchical = rest.strip_prefix("//");
    let authority = hierarchical
        .unwrap_or(value)
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    if SPECIAL.is_match(value) && (hierarchical.is_none() || authority.is_empty()) {
        return false;
    }
    // A scheme-like prefix can also be a username. Only opaque identifiers
    // may use @ here, and the domain must pass the same checks as a host.
    if let Some((_, domain)) = authority.split_once('@') {
        if hierarchical.is_some()
            || scheme.is_none()
            || !domain.is_ascii()
            || !LITERAL.is_match(domain)
        {
            return false;
        }
    }
    for candidate in authority.split('@') {
        let host = candidate
            .split(':')
            .next()
            .unwrap_or_default()
            .trim_end_matches('.')
            .to_ascii_lowercase();
        if matches!(host.as_str(), "auth.gradiated" | "auth.gradiated.svc")
            || host.starts_with("auth.gradiated.svc.")
        {
            return false;
        }
    }
    if hierarchical.is_some() {
        return authority.is_empty() || (authority.is_ascii() && LITERAL.is_match(authority));
    }
    scheme.is_some() || (authority.is_ascii() && !authority.contains('%'))
}

pub(super) fn product_endpoint(endpoint: &reqwest::Url) -> bool {
    matches!(
        (endpoint.scheme(), endpoint.port_or_known_default()),
        ("http", Some(3005)) | ("https", Some(443))
    ) && endpoint.host_str() == Some("api-training-internal.gradiated.svc")
        && endpoint.path() == "/api/auth/oauth2/token"
        && endpoint.query().is_none()
}

const SERVICE_SCOPES: &[&str] = &[
    "billing:prices",
    "billing:check",
    "billing:usage",
    "integrations:resolve",
    "actions:record",
];

fn build_private_client(ca: &Path) -> std::result::Result<Client, ()> {
    let pem = std::fs::read(ca).map_err(|_| ())?;
    let roots = reqwest::Certificate::from_pem_bundle(&pem).map_err(|_| ())?;
    if roots.is_empty() {
        return Err(());
    }
    roots
        .into_iter()
        .fold(
            Client::builder()
                .https_only(true)
                .no_proxy()
                .tls_built_in_root_certs(false)
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(2))
                .timeout(Duration::from_secs(6)),
            reqwest::ClientBuilder::add_root_certificate,
        )
        .build()
        .map_err(|_| ())
}

fn cached_private_client(ca: &Path) -> Result<Client> {
    static CLIENTS: OnceLock<Mutex<HashMap<PathBuf, Client>>> = OnceLock::new();
    let cache = CLIENTS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(client) = guard.get(ca) {
            return Ok(client.clone());
        }
    }
    let client = build_private_client(ca).map_err(|_| Problem::unavailable())?;
    if let Ok(mut guard) = cache.lock() {
        guard.insert(ca.to_path_buf(), client.clone());
    }
    Ok(client)
}

/// Private issuer client for Grad member delegations and service tokens.
pub(super) struct DeploymentExchange {
    client: Client,
    assertion: PathBuf,
    resource: String,
}

impl DeploymentExchange {
    pub(super) fn read(
        get: &impl Fn(&str) -> Option<String>,
        issuer: &str,
        audience: &str,
    ) -> std::result::Result<Option<Self>, ServerError> {
        let invalid =
            || ServerError::Configuration("Invalid private deployment exchange configuration");
        let (ca, assertion) = match (
            get("GRAD_CLOUD_DELEGATION_CA_FILE"),
            get("GRAD_CLOUD_DELEGATION_ASSERTION_FILE"),
        ) {
            (None, None) => return Ok(None),
            (Some(ca), Some(assertion)) => (PathBuf::from(ca), PathBuf::from(assertion)),
            _ => return Err(invalid()),
        };
        let resource = format!("{issuer}/internal");
        let internal = get("CLOUD_INTERNAL_API_URL")
            .and_then(|s| base(&s))
            .ok_or_else(invalid)?;
        let product = get("GRAD_CLOUD_CLIENT_ASSERTION_FILE").map(PathBuf::from);
        let endpoint = match get("GRAD_CLOUD_TOKEN_URL") {
            Some(raw) => Some(base(&raw).ok_or_else(invalid)?),
            None => None,
        };
        if !ca.is_absolute()
            || !assertion.is_absolute()
            || ca == assertion
            || issuer != audience
            || issuer != "https://api.gradiated.com"
            || get("GRAD_CLOUD_CLIENT_ID").is_some_and(|id| id != "service:grad")
            || get("GRAD_CLOUD_INTERNAL_AUDIENCE").is_some_and(|v| v != resource)
            || internal.path() != "/"
            || internal.query().is_some()
        {
            return Err(invalid());
        }
        if let Some(ref product) = product {
            if !product.is_absolute()
                || !std::fs::read_to_string(product)
                    .is_ok_and(|s| projection_allowed(&s, Some(PRODUCT_AUDIENCE)))
            {
                return Err(invalid());
            }
        }
        if let Some(ref endpoint) = endpoint {
            if endpoint.origin() != internal.origin() || !product_endpoint(endpoint) {
                return Err(invalid());
            }
        }
        if !std::fs::read_to_string(&assertion)
            .is_ok_and(|s| projection_allowed(&s, Some(PRIVATE_AUDIENCE)))
        {
            return Err(invalid());
        }
        let client = build_private_client(&ca).map_err(|_| invalid())?;
        Ok(Some(Self {
            client,
            assertion,
            resource,
        }))
    }

    pub(super) async fn authorize(&self, scope: &str, subject: &str) -> Result<String> {
        if !matches!(
            scope,
            "models:read" | "models:deploy" | super::deployments::PLAYGROUND_SCOPE | "keys:manage"
        ) {
            return Err(Problem::unavailable());
        }
        let data = request_token(
            self.client.post(PRIVATE_ENDPOINT),
            Assertion::Private(&self.assertion),
            "service:grad",
            &self.resource,
            scope,
            Some(subject),
        )
        .await?;
        private_grant(&data, scope)
    }
}

pub(super) async fn authorize_service_from_env(scope: &str) -> Option<Result<String>> {
    let ca = env::var("GRAD_CLOUD_DELEGATION_CA_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let assertion = env::var("GRAD_CLOUD_DELEGATION_ASSERTION_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty());
    if ca.is_none() && assertion.is_none() {
        return None;
    }
    if !SERVICE_SCOPES.contains(&scope) {
        return Some(Err(Problem::unavailable()));
    }
    let (Some(ca), Some(assertion)) = (ca, assertion) else {
        return Some(Err(Problem::unavailable()));
    };
    let ca_path = PathBuf::from(ca);
    let assertion_path = PathBuf::from(assertion);
    if !ca_path.is_absolute() || !assertion_path.is_absolute() || ca_path == assertion_path {
        return Some(Err(Problem::unavailable()));
    }
    let resource = match super::transport::setting("GRAD_CLOUD_INTERNAL_AUDIENCE") {
        Ok(resource) => resource,
        Err(_) => match super::transport::setting("GRAD_CLOUD_JWT_ISSUER") {
            Ok(issuer) => format!("{}/internal", issuer.trim_end_matches('/')),
            Err(e) => return Some(Err(e)),
        },
    };
    let client = match cached_private_client(&ca_path) {
        Ok(client) => client,
        Err(e) => return Some(Err(e)),
    };
    let data = match request_token(
        client.post(PRIVATE_ENDPOINT),
        Assertion::Private(&assertion_path),
        "service:grad",
        &resource,
        scope,
        None,
    )
    .await
    {
        Ok(data) => data,
        Err(e) => return Some(Err(e)),
    };
    Some(private_service_grant(&data, scope))
}

fn private_grant(data: &Value, scope: &str) -> Result<String> {
    if data["scope"] != scope
        || !data["token_type"]
            .as_str()
            .is_some_and(|kind| kind.eq_ignore_ascii_case("Bearer"))
        || data["issued_token_type"] != ACCESS_TYPE
        || !matches!(data["expires_in"].as_u64(), Some(1..=300))
    {
        return Err(Problem::unavailable());
    }
    data["access_token"]
        .as_str()
        .filter(|s| {
            gradiated_auth::classify_token(s)
                .is_ok_and(|token| token.kind == gradiated_auth::TokenKind::Access)
        })
        .map(str::to_owned)
        .ok_or_else(Problem::unavailable)
}

fn private_service_grant(data: &Value, scope: &str) -> Result<String> {
    if data["scope"] != scope
        || !data["token_type"]
            .as_str()
            .is_some_and(|kind| kind.eq_ignore_ascii_case("Bearer"))
        || !data["issued_token_type"].is_null()
        || !matches!(data["expires_in"].as_u64(), Some(1..=600))
    {
        return Err(Problem::unavailable());
    }
    data["access_token"]
        .as_str()
        .filter(|s| {
            gradiated_auth::classify_token(s)
                .is_ok_and(|token| token.kind == gradiated_auth::TokenKind::Access)
        })
        .map(str::to_owned)
        .ok_or_else(Problem::unavailable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Json, Router};
    use serde_json::json;

    const PRODUCT: &str = "https://api.gradiated.com";
    const PRODUCT_ENDPOINT: &str =
        "http://api-training-internal.gradiated.svc:3005/api/auth/oauth2/token";

    #[test]
    fn product_endpoint_requires_the_training_listener() {
        assert!(product_endpoint(&base(PRODUCT_ENDPOINT).unwrap()));
        assert!(product_endpoint(
            &base("https://api-training-internal.gradiated.svc:443/api/auth/oauth2/token").unwrap()
        ));
        assert!(!product_endpoint(
            &base("http://api-training-internal.gradiated.svc:3445/api/auth/oauth2/token").unwrap()
        ));
        for host in [
            "auth.gradiated",
            "auth.gradiated.svc",
            "auth.gradiated.svc.cluster.local.",
            "auth.gradiated.svc.corp.internal",
            "192.0.2.1",
            "[::1]",
        ] {
            let url = base(&format!("https://{host}/api/auth/oauth2/token")).unwrap();
            assert!(!product_endpoint(&url));
        }
    }

    fn projected(aud: Value) -> String {
        let payload = URL_SAFE_NO_PAD.encode(json!({"aud":aud}).to_string());
        format!("header.{payload}.signature")
    }

    #[test]
    fn only_unpaired_product_accepts_opaque_assertions() {
        for token in ["opaque", "region.token", "region.zone.token", "a.b.c.d.e"] {
            assert!(projection_allowed(token, None));
            for audience in [PRODUCT_AUDIENCE, PRIVATE_AUDIENCE] {
                assert!(!projection_allowed(token, Some(audience)));
            }
        }
        assert!(!projection_allowed("  ", None));
    }

    #[test]
    fn a_projection_always_needs_one_explicit_audience() {
        let legacy = URL_SAFE_NO_PAD.encode(br#"{"iss":"kubernetes/serviceaccount"}"#);
        for expected in [None, Some(PRODUCT_AUDIENCE), Some(PRIVATE_AUDIENCE)] {
            assert!(!projection_allowed(
                &format!("header.{legacy}.signature"),
                expected
            ));
        }
        assert!(!projection_allowed(&projected(json!(" ")), None));
        assert!(!projection_allowed(&projected(json!(["a", "b"])), None));
        assert!(!projection_allowed(&projected(Value::Null), None));
        assert!(!projection_allowed(&projected(json!([])), None));
    }

    #[test]
    fn product_projection_matches_helm() {
        for case in include_str!("../../tests/fixtures/product-audiences.txt").lines() {
            let (result, encoded) = case.split_once(' ').unwrap();
            let aud: String = serde_json::from_str(encoded).unwrap();
            for value in [json!(aud), json!([aud])] {
                assert_eq!(
                    projection_allowed(&projected(value), None),
                    result == "allow",
                    "{case}"
                );
            }
        }
    }

    #[test]
    fn product_only_never_forwards_private_audiences() {
        for aud in [
            json!(PRIVATE_AUDIENCE),
            json!([PRIVATE_AUDIENCE]),
            json!([PRIVATE_AUDIENCE, PRODUCT_AUDIENCE]),
            json!([PRODUCT_AUDIENCE, PRIVATE_AUDIENCE]),
            json!(PRIVATE_ENDPOINT),
            json!("https://auth.gradiated.svc.corp.internal/api/auth/oauth2/token"),
            json!("auth.gradiated.svc"),
            json!("auth.gradiated.svc:3445"),
            json!("spiffe://AUTH.GRADIATED.SVC/x"),
            json!("https://%61uth.gradiated.svc/token"),
            json!([
                "product",
                "https://auth.gradiated.svc.cluster.local.:3445/token/"
            ]),
        ] {
            let token = projected(aud);
            assert!(!projection_allowed(&token, None));
            assert!(!projection_allowed(
                &token.replace(".signature", "=.signature"),
                None
            ));
            assert!(!projection_allowed(&token, Some(PRODUCT_AUDIENCE)));
        }
    }

    #[test]
    fn only_the_private_projection_is_sent() {
        let private_assertion = |token: &str| projection_allowed(token, Some(PRIVATE_AUDIENCE));
        for aud in [
            json!([PRODUCT]),
            json!([PRODUCT, PRIVATE_AUDIENCE]),
            json!([]),
            json!(PRODUCT),
        ] {
            assert!(!private_assertion(&projected(aud)));
        }
        assert!(!private_assertion("bad"));
        assert!(private_assertion(&projected(json!(PRIVATE_AUDIENCE))));
        assert!(private_assertion(&projected(json!([PRIVATE_AUDIENCE]))));
    }

    #[test]
    fn only_absent_settings_select_product() {
        let temp = tempfile::tempdir().unwrap();
        let product = temp.path().join("product");
        std::fs::write(&product, projected(json!([PRODUCT_AUDIENCE]))).unwrap();
        let read = |ca: Option<&str>, assertion: Option<&str>| {
            DeploymentExchange::read(
                &|name| {
                    match name {
                        "GRAD_CLOUD_TOKEN_URL" => Some(PRODUCT_ENDPOINT),
                        "CLOUD_INTERNAL_API_URL" => {
                            Some("http://api-training-internal.gradiated.svc:3005")
                        }
                        "GRAD_CLOUD_CLIENT_ASSERTION_FILE" => product.to_str(),
                        "GRAD_CLOUD_DELEGATION_CA_FILE" => ca,
                        "GRAD_CLOUD_DELEGATION_ASSERTION_FILE" => assertion,
                        _ => None,
                    }
                    .map(str::to_owned)
                },
                PRODUCT,
                PRODUCT,
            )
        };
        assert!(matches!(read(None, None), Ok(None)));
        let ca = temp.path().join("ca.crt");
        let assertion = temp.path().join("token");
        std::fs::write(&ca, "not a certificate").unwrap();
        std::fs::write(&assertion, projected(json!([PRIVATE_AUDIENCE]))).unwrap();
        assert!(read(ca.to_str(), assertion.to_str()).is_err());
        // Self-signed test CA. Only the public certificate is needed.
        std::fs::write(
            &ca,
            "-----BEGIN CERTIFICATE-----
MIIBjTCCATOgAwIBAgIUQD3w4cd39wu7xp49CmrqXvzmvQkwCgYIKoZIzj0EAwIw
HDEaMBgGA1UEAwwRZ3JhZC10ZXN0LmludmFsaWQwHhcNMjcwMTAxMDg1MTU0WhcN
MzYxMjI5MDg1MTU0WjAcMRowGAYDVQQDDBFncmFkLXRlc3QuaW52YWxpZDBZMBMG
ByqGSM49AgEGCCqGSM49AwEHA0IABJUP6r+VVnx9AzR4jtWlfY1Qx+gjPiNi8v0H
mFQhrzitk+NXCuJU6nEHtWiKQS/cUqAvlnd1vsxajPQDsooLvSKjUzBRMB0GA1Ud
DgQWBBQQ4GAHeHAlLIz9gzmmFnUEou19iTAfBgNVHSMEGDAWgBQQ4GAHeHAlLIz9
gzmmFnUEou19iTAPBgNVHRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0gAMEUCICwY
PZGt02ro3QAqXvU+FfWSEnZPUztoEfg5JNZRZ7F+AiEAhTxW1FlK2khI6twD41fj
IU1rI5PXvOYRgQlfZ4nQlR8=
-----END CERTIFICATE-----
",
        )
        .unwrap();
        assert!(matches!(read(ca.to_str(), assertion.to_str()), Ok(Some(_))));
        #[cfg(unix)]
        {
            // Both aliases read a product audience from the private mount.
            let alias = temp.path().join("alias");
            std::os::unix::fs::symlink(&product, &alias).unwrap();
            assert!(read(ca.to_str(), alias.to_str()).is_err());
            let hard_link = temp.path().join("hard-link");
            std::fs::hard_link(&product, &hard_link).unwrap();
            assert!(read(ca.to_str(), hard_link.to_str()).is_err());
        }
        std::fs::write(&product, projected(json!([PRIVATE_AUDIENCE]))).unwrap();
        assert!(read(ca.to_str(), assertion.to_str()).is_err());
        std::fs::write(&product, projected(json!([PRODUCT_AUDIENCE]))).unwrap();
        std::fs::write(&assertion, projected(json!([PRODUCT_AUDIENCE]))).unwrap();
        let (ca, assertion) = (ca.to_str(), assertion.to_str());
        for (root, file) in [
            (None, assertion),
            (ca, None),
            (Some(""), Some("")),
            (ca, assertion),
            (ca, product.to_str()),
        ] {
            assert!(read(root, file).is_err());
        }
    }

    #[test]
    fn requires_single_scope_short_lived_access_response() {
        for scope in [
            "models:read",
            "models:deploy",
            "playground:issue",
            "keys:manage",
        ] {
            let response = json!({"access_token":"grada_synthetic","token_type":"Bearer",
                "issued_token_type": ACCESS_TYPE, "expires_in":300,"scope":scope});
            assert!(private_grant(&response, scope).is_ok());
            let mut lowercase = response.clone();
            lowercase["token_type"] = json!("bearer");
            assert!(private_grant(&lowercase, scope).is_ok());
            for (field, value) in [
                ("access_token", json!("gradr_synthetic")),
                ("token_type", json!("Basic")),
                ("issued_token_type", json!(null)),
                ("scope", json!("models:read models:deploy")),
                ("expires_in", json!(301)),
                ("expires_in", json!(0)),
            ] {
                let mut invalid = response.clone();
                invalid[field] = value;
                assert!(private_grant(&invalid, scope).is_err());
            }
        }
        for scope in SERVICE_SCOPES {
            let response = json!({"access_token":"grada_synthetic","token_type":"Bearer",
                "expires_in":600,"scope":scope});
            assert!(private_service_grant(&response, scope).is_ok());
            for (field, value) in [
                ("access_token", json!("gradr_synthetic")),
                ("token_type", json!("Basic")),
                ("issued_token_type", json!(ACCESS_TYPE)),
                ("scope", json!("models:read")),
                ("expires_in", json!(601)),
                ("expires_in", json!(0)),
            ] {
                let mut invalid = response.clone();
                invalid[field] = value;
                assert!(private_service_grant(&invalid, scope).is_err());
            }
        }
    }

    #[test]
    fn private_exchange_also_works_without_retired_product_token_settings() {
        let temp = tempfile::tempdir().unwrap();
        let ca = temp.path().join("ca.crt");
        let assertion = temp.path().join("token");
        std::fs::write(
            &ca,
            "-----BEGIN CERTIFICATE-----
MIIBjTCCATOgAwIBAgIUQD3w4cd39wu7xp49CmrqXvzmvQkwCgYIKoZIzj0EAwIw
HDEaMBgGA1UEAwwRZ3JhZC10ZXN0LmludmFsaWQwHhcNMjcwMTAxMDg1MTU0WhcN
MzYxMjI5MDg1MTU0WjAcMRowGAYDVQQDDBFncmFkLXRlc3QuaW52YWxpZDBZMBMG
ByqGSM49AgEGCCqGSM49AwEHA0IABJUP6r+VVnx9AzR4jtWlfY1Qx+gjPiNi8v0H
mFQhrzitk+NXCuJU6nEHtWiKQS/cUqAvlnd1vsxajPQDsooLvSKjUzBRMB0GA1Ud
DgQWBBQQ4GAHeHAlLIz9gzmmFnUEou19iTAfBgNVHSMEGDAWgBQQ4GAHeHAlLIz9
gzmmFnUEou19iTAPBgNVHRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0gAMEUCICwY
PZGt02ro3QAqXvU+FfWSEnZPUztoEfg5JNZRZ7F+AiEAhTxW1FlK2khI6twD41fj
IU1rI5PXvOYRgQlfZ4nQlR8=
-----END CERTIFICATE-----
",
        )
        .unwrap();
        std::fs::write(&assertion, projected(json!([PRIVATE_AUDIENCE]))).unwrap();
        let read = DeploymentExchange::read(
            &|key| {
                match key {
                    "CLOUD_INTERNAL_API_URL" => {
                        Some("http://api-training-internal.gradiated.svc:3005")
                    }
                    "GRAD_CLOUD_DELEGATION_CA_FILE" => ca.to_str(),
                    "GRAD_CLOUD_DELEGATION_ASSERTION_FILE" => assertion.to_str(),
                    _ => None,
                }
                .map(str::to_owned)
            },
            PRODUCT,
            PRODUCT,
        );
        assert!(matches!(read, Ok(Some(_))));
    }

    #[tokio::test]
    async fn exchange_rereads_the_projection_and_preserves_the_grant() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/token", listener.local_addr().unwrap());
        let app = Router::new()
            .route(
                "/deny",
                post(|| async {
                    (
                        reqwest::StatusCode::BAD_REQUEST,
                        Json(json!({"error":"invalid_scope"})),
                    )
                }),
            )
            .route(
                "/token",
                post(|body: String| async move { Json(json!({"body":body})) }),
            );
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let file = tempfile::NamedTempFile::new().unwrap();
        let client = Client::builder().no_proxy().build().unwrap();
        for marker in ["first", "rotated"] {
            let projection = projected(json!([PRIVATE_AUDIENCE])).replace("header", marker);
            std::fs::write(file.path(), format!("{projection}\n")).unwrap();
            let response = request_token(
                client.post(&url),
                Assertion::Private(file.path()),
                "service:grad",
                "https://issuer.test/internal",
                "playground:issue",
                Some("subject"),
            )
            .await
            .unwrap();
            let body = response["body"].as_str().unwrap();
            let fields = body.split('&').collect::<Vec<_>>();
            assert_eq!(fields.len(), 8);
            for expected in [
                "client_id=service%3Agrad",
                "subject_token=subject",
                "scope=playground%3Aissue",
                "resource=https%3A%2F%2Fissuer.test%2Finternal",
                "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Atoken-exchange",
                &format!("client_assertion={projection}"),
            ] {
                assert!(fields.contains(&expected));
            }
        }
        let denial = request_token(
            client.post(url.replace("/token", "/deny")),
            Assertion::Private(file.path()),
            "service:grad",
            "https://api.gradiated.com/internal",
            "models:deploy",
            Some("subject"),
        )
        .await
        .unwrap_err();
        assert_eq!(denial.status, reqwest::StatusCode::FORBIDDEN);
        // A bad rotation must fail locally. The mock endpoint accepts every request.
        std::fs::write(file.path(), projected(json!([PRODUCT_AUDIENCE]))).unwrap();
        assert!(request_token(
            client.post(&url),
            Assertion::Private(file.path()),
            "service:grad",
            "https://issuer.test/internal",
            "playground:issue",
            Some("subject")
        )
        .await
        .is_err());
        let product = || {
            request_token(
                client.post(&url),
                Assertion::Product(file.path(), Some(PRODUCT_AUDIENCE)),
                "service:grad",
                "https://api.gradiated.com/internal",
                "keys:manage",
                Some("subject"),
            )
        };
        assert!(product().await.is_ok());
        for aud in [
            json!([PRIVATE_AUDIENCE]),
            json!([PRIVATE_AUDIENCE, PRODUCT_AUDIENCE]),
            json!("other"),
        ] {
            std::fs::write(file.path(), projected(aud)).unwrap();
            assert!(product().await.is_err());
        }
        task.abort();
    }
}
