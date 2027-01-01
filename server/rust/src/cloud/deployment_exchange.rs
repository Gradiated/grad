//! Deployment and playground delegation from a direct product login.
use super::{
    base,
    transport::{request_token, Assertion, ACCESS_TYPE},
    ServerError,
};
use crate::error::{Problem, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use reqwest::Client;
use serde_json::Value;
use std::{path::PathBuf, time::Duration};

const PRIVATE_ENDPOINT: &str = "https://auth.gradiated.svc:3445/api/auth/oauth2/token";

const PRIVATE_AUDIENCE: &str = "https://auth.gradiated.svc/api/auth/oauth2/token";

// A destination check before sending the projection. TokenReview remains
// responsible for authenticating the assertion at the issuer.
pub(super) fn private_assertion(token: &str) -> bool {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Audience {
        Single(String),
        List([String; 1]),
    }
    #[derive(serde::Deserialize)]
    struct Projection {
        aud: Audience,
    }
    let mut parts = token.trim().split('.');
    let (Some(header), Some(payload), Some(signature), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    !header.is_empty()
        && !signature.is_empty()
        && URL_SAFE_NO_PAD
            .decode(payload)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Projection>(&bytes).ok())
            .is_some_and(|claims| match claims.aud {
                Audience::Single(aud) | Audience::List([aud]) => aud == PRIVATE_AUDIENCE,
            })
}

/// Only the deployment bridge uses this client. Product credentials and key
/// management keep their own assertion, endpoint and trust roots.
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
        let product = get("GRAD_CLOUD_CLIENT_ASSERTION_FILE")
            .map(PathBuf::from)
            .ok_or_else(invalid)?;
        let internal = get("CLOUD_INTERNAL_API_URL")
            .and_then(|s| base(&s))
            .ok_or_else(invalid)?;
        let endpoint = get("GRAD_CLOUD_TOKEN_URL")
            .and_then(|s| base(&s))
            .ok_or_else(invalid)?;
        if !ca.is_absolute()
            || !assertion.is_absolute()
            || ca == assertion
            || issuer != audience
            || issuer.ends_with('/')
            || !base(issuer).is_some_and(|url| url.scheme() == "https" && url.query().is_none())
            || get("GRAD_CLOUD_CLIENT_ID").is_some_and(|id| id != "service:grad")
            || get("GRAD_CLOUD_INTERNAL_AUDIENCE").is_some_and(|v| v != resource)
            || !product.is_absolute()
            || product.canonicalize().map_err(|_| invalid())?
                == assertion.canonicalize().map_err(|_| invalid())?
            || endpoint.origin() != internal.origin()
            || endpoint.host_str().is_none_or(|host| {
                matches!(
                    host.trim_end_matches('.'),
                    "auth.gradiated.svc" | "auth.gradiated.svc.cluster.local"
                )
            })
        {
            return Err(invalid());
        }
        let pem = std::fs::read(ca).map_err(|_| invalid())?;
        let roots = reqwest::Certificate::from_pem_bundle(&pem).map_err(|_| invalid())?;
        if roots.is_empty()
            || !std::fs::read_to_string(&assertion).is_ok_and(|s| private_assertion(&s))
        {
            return Err(invalid());
        }
        let client = roots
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
            .map_err(|_| invalid())?;
        Ok(Some(Self {
            client,
            assertion,
            resource,
        }))
    }

    pub(super) async fn authorize(&self, scope: &str, subject: &str) -> Result<String> {
        if !matches!(
            scope,
            "models:read" | "models:deploy" | super::deployments::PLAYGROUND_SCOPE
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

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Json, Router};
    use serde_json::json;

    const PRODUCT: &str = "https://issuer.test";

    fn projected(aud: Value) -> String {
        let payload = URL_SAFE_NO_PAD.encode(json!({"aud":aud}).to_string());
        format!("header.{payload}.signature")
    }

    #[test]
    fn only_the_private_projection_is_sent() {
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
        std::fs::write(&product, projected(json!([PRODUCT]))).unwrap();
        let read = |ca: Option<&str>, assertion: Option<&str>| {
            DeploymentExchange::read(
                &|name| {
                    match name {
                        "GRAD_CLOUD_TOKEN_URL" => Some("https://issuer.test/token"),
                        "CLOUD_INTERNAL_API_URL" => Some(PRODUCT),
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
            let alias = temp.path().join("alias");
            std::os::unix::fs::symlink(&product, &alias).unwrap();
            assert!(read(ca.to_str(), alias.to_str()).is_err());
            // Even a private-audience file cannot double as the product projection.
            std::fs::write(&product, projected(json!([PRIVATE_AUDIENCE]))).unwrap();
            assert!(read(ca.to_str(), alias.to_str()).is_err());
        }
        std::fs::write(&assertion, projected(json!([PRODUCT]))).unwrap();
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
        for scope in ["models:read", "models:deploy", "playground:issue"] {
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
    }

    #[tokio::test]
    async fn exchange_rereads_the_projection_and_preserves_the_grant() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/token", listener.local_addr().unwrap());
        let app = Router::new().route(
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
        // A bad rotation must fail locally. The mock endpoint accepts every request.
        std::fs::write(file.path(), projected(json!([PRODUCT]))).unwrap();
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
        task.abort();
    }
}
