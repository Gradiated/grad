use crate::{
    auth::{unauthorized, Principal},
    error::{Problem, Result},
    ServerError,
};
use axum::http::{header::AUTHORIZATION, HeaderMap, StatusCode};
use grad_store::Store;
use gradiated_auth::{
    parse_bearer, Bearer, Expected, HttpJwksSource, Jwks, Subject, TokenKind, Verifier, VerifyError,
};
use reqwest::Url;

use sha2::{Digest, Sha256};
use std::sync::Arc;

pub(crate) struct Cloud {
    db: Store,
    schema: String,
    verifier: Verifier,
    clients: Vec<String>,
}

pub(crate) fn base(raw: &str) -> Option<Url> {
    let url = Url::parse(raw).ok()?;
    let host = url.host_str()?;
    let internal = matches!(host, "localhost" | "127.0.0.1" | "[::1]")
        || host.ends_with(".svc")
        || host.ends_with(".svc.cluster.local");
    if (url.scheme() == "https" || (url.scheme() == "http" && internal))
        && url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none()
    {
        Some(url)
    } else {
        None
    }
}

fn token(headers: &HeaderMap) -> Result<gradiated_auth::Classified<'_>> {
    let mut keys = headers.get_all(AUTHORIZATION).iter();
    let value = keys.next().ok_or_else(unauthorized)?;
    if keys.next().is_some() {
        return Err(unauthorized());
    }
    match parse_bearer(&[value.as_bytes()], &[], &[]) {
        Bearer::Token(token) => Ok(token),
        _ => Err(unauthorized()),
    }
}
impl Cloud {
    pub(crate) async fn retention_days(
        &self,
        workspace: &str,
    ) -> std::result::Result<Option<i32>, grad_store::StoreError> {
        let row = self
            .db
            .auth_query_opt(
                format!(
                    "SELECT {}.grad_retention_days_v1($1::text::uuid)::integer",
                    self.schema
                ),
                [workspace.to_owned()],
            )
            .await?
            .ok_or(grad_store::StoreError::InvalidRecord)?;
        Ok(row.try_get(0)?)
    }

    pub(crate) fn read(
        get: &impl Fn(&str) -> Option<String>,
    ) -> std::result::Result<Self, ServerError> {
        let invalid = ServerError::Configuration(
            "Cloud authentication requires a valid auth database, issuer and JWKS URL",
        );
        let issuer = get("GRAD_CLOUD_JWT_ISSUER")
            .filter(|s| !s.trim().is_empty())
            .ok_or(invalid)?;
        let audience = get("GRAD_CLOUD_TRAINING_AUDIENCE").unwrap_or_else(|| issuer.clone());
        let keys = get("GRAD_CLOUD_JWKS_URL")
            .and_then(|s| base(&s))
            .ok_or(ServerError::Configuration("Invalid cloud signing key URL"))?;
        let source = HttpJwksSource::new(keys.as_str())
            .map_err(|_| ServerError::Configuration("Invalid JWKS client"))?;
        let schema = get("GRAD_CLOUD_AUTH_SCHEMA").unwrap_or_else(|| "public".into());
        if !(1..=63).contains(&schema.len())
            || !schema
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(ServerError::Configuration("Invalid cloud auth schema"));
        }
        let keys = Jwks::new(Arc::new(source));
        Ok(Self {
            schema,
            db: Store::connect_auth_lazy(
                &get("GRAD_CLOUD_AUTH_DATABASE_URL")
                    .ok_or(ServerError::Configuration("Missing cloud auth database"))?,
                get("GRAD_CLOUD_AUTH_POOL_SIZE")
                    .filter(|s| !s.trim().is_empty())
                    .as_deref()
                    .unwrap_or("10")
                    .trim()
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=10).contains(n))
                    .ok_or(ServerError::Configuration(
                        "GRAD_CLOUD_AUTH_POOL_SIZE must be an integer from 1 to 10",
                    ))?,
            )?,
            verifier: Verifier::new(keys, Expected::new(issuer, audience)),
            clients: get("GRAD_CLOUD_USER_CLIENTS")
                .unwrap_or_else(|| "grad-cli,gradiated-console".into())
                .split(',')
                .map(|s| s.trim().to_owned())
                .collect(),
        })
    }
    async fn verify(&self, jwt: &str) -> Result<gradiated_auth::Principal> {
        self.verifier
            .verify_now(&format!("grada_{jwt}"))
            .await
            .map_err(|e| match e {
                VerifyError::KeysUnavailable => Problem::unavailable(),
                _ => unauthorized(),
            })
    }
    /// A member's own first-party login (grad or the console), not an MCP
    /// agent's or any other delegated token.
    fn is_direct(&self, p: &gradiated_auth::Principal) -> bool {
        p.is_user()
            && self.clients.contains(&p.client_id)
            && p.act.is_none()
            && p.has_scope("training")
    }
    /// Whether the request carries a direct login (see `is_direct`).
    pub(crate) async fn is_login(&self, headers: &HeaderMap) -> Result<bool> {
        let raw = token(headers)?;
        Ok(raw.kind == TokenKind::Access && self.is_direct(&self.verify(raw.secret).await?))
    }
    pub(crate) async fn authenticate(&self, headers: &HeaderMap) -> Result<Principal> {
        let raw = token(headers)?;
        let (row, limit) = match raw.kind {
            TokenKind::Access => {
                let p = self.verify(raw.secret).await?;
                let (Subject::User(user), Some(ws), Some(org)) = (&p.subject, p.ws, p.org) else {
                    return Err(unauthorized());
                };
                let direct = self.is_direct(&p);
                let mcp = p.client_id == "service:mcp"
                    && p.act.as_deref() == Some("service:mcp")
                    && p.scopes == ["training:mcp"];
                if !direct && !mcp {
                    return Err(unauthorized());
                }
                let row=self.db.auth_query_opt(format!("SELECT workspace_id::text,role,status,NULL::text[],'user:'||user_id::text,workspace_name FROM {}.grad_lookup_member_v1($1::text::uuid,$2::text::uuid)
                    WHERE organization_id=$3::text::uuid AND user_id=$1::text::uuid AND workspace_id=$2::text::uuid LIMIT 1",self.schema),
                    [user.to_string(),ws.to_string(),org.to_string()]).await?;
                (row, mcp)
            }
            TokenKind::Refresh => return Err(unauthorized()),
            TokenKind::Unknown
                if raw.secret.starts_with("eyJ") && raw.secret.matches('.').count() == 2 =>
            {
                return Err(unauthorized());
            }
            _ => {
                let digest = Sha256::digest(raw.secret.as_bytes()).to_vec();
                (self.db.auth_query_opt(format!("SELECT workspace_id::text,role,status,scopes,actor,NULL::text FROM {}.grad_lookup_key_v1($1::bytea)
                    WHERE expires_at IS NULL OR expires_at>statement_timestamp() LIMIT 1",self.schema),[digest]).await?,false)
            }
        };
        let row = row.ok_or_else(unauthorized)?;
        if row.get::<_, &str>(2) != "active" {
            return Err(Problem::new(
                StatusCode::FORBIDDEN,
                "workspace_suspended",
                "Forbidden",
                "This workspace is suspended.",
            ));
        }
        let scopes = role_scopes(row.get(1), row.get(3), limit)?;
        Ok(Principal {
            actor: row.get(4),
            workspace_name: row.get(5),
            workspace: row.get(0),
            scopes,
        })
    }
}
fn role_scopes(role: &str, requested: Option<Vec<String>>, mcp: bool) -> Result<Vec<String>> {
    let member = [
        "datasets:read",
        "datasets:write",
        "runs:read",
        "runs:write",
        "artifacts:read",
        "artifacts:write",
        "sources:read",
    ];
    if !matches!(role, "admin" | "member") {
        return Err(unauthorized());
    }
    if mcp {
        return Ok(member[..5].iter().map(|s| s.to_string()).collect());
    }
    if let Some(mut scopes) = requested.filter(|s| !s.is_empty()) {
        scopes.retain(|s| role == "admin" || member.contains(&s.as_str()));
        Ok(scopes)
    } else if role == "admin" {
        Ok(vec!["admin".into()])
    } else {
        Ok(member.into_iter().map(String::from).collect())
    }
}

pub(crate) enum ServiceRoute<'a> {
    Artifact { workspace: &'a str, id: &'a str },
    IntegrationUsage { workspace: &'a str, id: &'a str },
    IntegrationRotated { workspace: &'a str, id: &'a str },
    SharedRun,
}

fn forbidden_scope() -> Problem {
    Problem::new(
        StatusCode::FORBIDDEN,
        "forbidden",
        "Forbidden",
        "The service grant does not authorize this request.",
    )
}

fn service_scope(p: &gradiated_auth::Principal, route: ServiceRoute<'_>) -> Result<&'static str> {
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};

    if !matches!(p.subject, Subject::Service(_)) || p.act.is_some() {
        return Err(unauthorized());
    }

    let (client, operations, ws, id): (_, &[&str], _, _) = match route {
        ServiceRoute::Artifact { workspace, id } => (
            "service:inference",
            &["artifacts:pin", "artifacts:read"],
            workspace,
            id,
        ),
        ServiceRoute::IntegrationUsage { workspace, id } => {
            ("service:api", &["integrations:usage"], workspace, id)
        }
        ServiceRoute::IntegrationRotated { workspace, id } => {
            ("service:api", &["integrations:rotated"], workspace, id)
        }
        ServiceRoute::SharedRun => {
            return p
                .has_scope("runs:share")
                .then_some("runs:share")
                .ok_or_else(forbidden_scope)
        }
    };

    if p.subject.sub() != p.client_id {
        return Err(unauthorized());
    }

    if p.client_id != client
        || p.scopes.len() != 2
        || id.is_empty()
        || !uuid::Uuid::parse_str(ws).is_ok_and(|uuid| uuid.hyphenated().to_string() == ws)
    {
        return Err(forbidden_scope());
    }
    // Axum has already decoded the path. Compare the signed scope to these exact bytes.
    let resource = format!("resource:{ws}:{}", URL_SAFE_NO_PAD.encode(id));
    if !p.has_scope(&resource) {
        return Err(forbidden_scope());
    }
    operations
        .iter()
        .copied()
        .find(|scope| p.has_scope(scope))
        .ok_or_else(forbidden_scope)
}

pub(crate) async fn service(
    cloud: Option<&Cloud>,
    headers: &HeaderMap,
    route: ServiceRoute<'_>,
) -> Result<&'static str> {
    let cloud = cloud.ok_or_else(unauthorized)?;
    let raw = token(headers)?;
    if raw.kind != TokenKind::Access {
        return Err(unauthorized());
    }
    service_scope(&cloud.verify(raw.secret).await?, route)
}

mod deployments;
pub(crate) mod keys;
mod transport;
pub(crate) use deployments::routes;
pub(crate) use transport::{channel, request, traces};
pub(crate) fn is_session(headers: &HeaderMap) -> bool {
    token(headers).is_ok_and(|t| t.kind == TokenKind::Access)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WORKSPACE: &str = "38e54275-71af-451e-ae62-a3725b95809d";

    fn service_principal(name: &str, scopes: &[&str]) -> gradiated_auth::Principal {
        gradiated_auth::Principal {
            subject: Subject::Service(name.into()),
            client_id: format!("service:{name}"),
            act: None,
            scopes: scopes.iter().map(|s| (*s).into()).collect(),
            ws: None,
            org: None,
            iat: 0,
            exp: 300,
            jti: None,
        }
    }

    #[test]
    fn artifact_grants_bind_one_operation_to_one_decoded_reference() {
        let artifact = |id| ServiceRoute::Artifact {
            workspace: WORKSPACE,
            id,
        };
        let resource = "resource:38e54275-71af-451e-ae62-a3725b95809d:ZGVtb0BsYXRlc3Q";
        let read = service_principal("inference", &["artifacts:read", resource]);
        assert_eq!(
            service_scope(&read, artifact("demo@latest")).unwrap(),
            "artifacts:read"
        );
        let pin = service_principal("inference", &[resource, "artifacts:pin"]);
        assert_eq!(
            service_scope(&pin, artifact("demo@latest")).unwrap(),
            "artifacts:pin"
        );
        for principal in [&read, &pin] {
            for id in ["demo%40latest", "demo@other", "Demo@latest"] {
                assert!(service_scope(principal, artifact(id)).is_err());
            }
            assert!(service_scope(
                principal,
                ServiceRoute::Artifact {
                    workspace: "38e54275-71af-451e-ae62-a3725b95809e",
                    id: "demo@latest"
                }
            )
            .is_err());
        }
        let padded = format!("{resource}=");
        for scopes in [
            vec!["artifacts:read"],
            vec!["artifacts:pin"],
            vec!["artifacts:pin", "artifacts:read"],
            vec!["artifacts:read", &padded],
            vec![resource, resource],
            vec![resource, "artifacts:read", "artifacts:pin"],
            vec![resource, "artifacts:pin", "resource:other:aWQ"],
        ] {
            let principal = service_principal("inference", &scopes);
            assert_eq!(
                service_scope(&principal, artifact("demo@latest"))
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
        }
        let wrong_client = service_principal("api", &["artifacts:pin", resource]);
        assert!(service_scope(&wrong_client, artifact("demo@latest")).is_err());
        let mismatch = gradiated_auth::Principal {
            client_id: "service:inference".into(),
            ..wrong_client
        };
        assert_eq!(
            service_scope(&mismatch, artifact("demo@latest"))
                .unwrap_err()
                .status,
            StatusCode::UNAUTHORIZED
        );
    }

    #[test]
    fn callbacks_check_the_operation_service_and_integration() {
        let resource = "resource:38e54275-71af-451e-ae62-a3725b95809d:aW50X2E";
        let usage = || ServiceRoute::IntegrationUsage {
            workspace: WORKSPACE,
            id: "int_a",
        };
        let rotated = || ServiceRoute::IntegrationRotated {
            workspace: WORKSPACE,
            id: "int_a",
        };
        let read = service_principal("api", &["integrations:usage", resource]);
        let notify = service_principal("api", &[resource, "integrations:rotated"]);
        assert!(service_scope(&read, usage()).is_ok());
        assert!(service_scope(&notify, rotated()).is_ok());
        assert!(service_scope(&read, rotated()).is_err());
        assert!(service_scope(&notify, usage()).is_err());
        assert!(service_scope(
            &notify,
            ServiceRoute::IntegrationRotated {
                workspace: WORKSPACE,
                id: "int_b"
            }
        )
        .is_err());
        let other = service_principal("inference", &["integrations:usage", resource]);
        assert!(service_scope(&other, usage()).is_err());
        let mismatch = gradiated_auth::Principal {
            client_id: "service:api".into(),
            ..other
        };
        assert_eq!(
            service_scope(&mismatch, usage()).unwrap_err().status,
            StatusCode::UNAUTHORIZED
        );

        let share = service_principal("api", &["runs:share"]);
        assert!(service_scope(&share, ServiceRoute::SharedRun).is_ok());
        assert!(service_scope(&share, usage()).is_err());
        assert!(service_scope(&read, ServiceRoute::SharedRun).is_err());
    }

    #[test]
    fn shared_runs_keep_their_separate_service_scope() {
        let mut caller = service_principal("api", &["runs:share"]);
        caller.client_id = "product-api".into();
        let shared = |p: &gradiated_auth::Principal| service_scope(p, ServiceRoute::SharedRun);

        assert_eq!(shared(&caller).unwrap(), "runs:share");
        caller.act = Some("service:mcp".into());
        assert_eq!(
            shared(&caller).unwrap_err().status,
            StatusCode::UNAUTHORIZED
        );

        caller.act = None;
        caller.subject = Subject::User(uuid::Uuid::nil());
        assert_eq!(
            shared(&caller).unwrap_err().status,
            StatusCode::UNAUTHORIZED
        );
    }

    #[tokio::test]
    async fn only_oauth_service_tokens_authorize_internal_routes() {
        let mut cloud = Cloud::read(&|key| match key {
            "GRAD_CLOUD_JWT_ISSUER" => Some("https://issuer.test".into()),
            "GRAD_CLOUD_JWKS_URL" => Some("https://issuer.test/keys".into()),
            "GRAD_CLOUD_AUTH_DATABASE_URL" => Some("postgres://localhost/unused".into()),
            "GRAD_CLOUD_LEGACY_USER_JWTS" | "GRAD_CLOUD_LEGACY_SERVICE_JWTS" => Some("true".into()),
            _ => None,
        })
        .unwrap();
        use base64::{engine::general_purpose::URL_SAFE_NO_PAD as B64, Engine as _};
        use ring::{
            rand::SystemRandom,
            signature::{EcdsaKeyPair, KeyPair, ECDSA_P256_SHA256_FIXED_SIGNING},
        };
        use serde_json::json;

        let rng = SystemRandom::new();
        let alg = &ECDSA_P256_SHA256_FIXED_SIGNING;
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(alg, &rng).unwrap();
        let key = EcdsaKeyPair::from_pkcs8(alg, pkcs8.as_ref(), &rng).unwrap();
        let point = key.public_key().as_ref();
        let jwks = json!({"keys": [{
            "kid":"fixture", "alg":"ES256", "kty":"EC", "crv":"P-256", "use":"sig",
            "x": B64.encode(&point[1..33]), "y": B64.encode(&point[33..])
        }]});
        let keys = Jwks::new(Arc::new(
            HttpJwksSource::new("https://issuer.test/keys").unwrap(),
        ));
        keys.install(gradiated_auth::KeySet::parse(jwks.to_string().as_bytes()).unwrap());
        cloud.verifier = Verifier::new(keys, cloud.verifier.expected().clone());
        let now = time::OffsetDateTime::now_utc().unix_timestamp();
        let sign = |typ: &str, mut claims: serde_json::Value| {
            let header = json!({"alg":"ES256","kid":"fixture","typ":typ});
            claims["iss"] = json!("https://issuer.test");
            claims["iat"] = json!(now);
            claims["exp"] = json!(now + 300);
            let signed = format!(
                "{}.{}",
                B64.encode(header.to_string()),
                B64.encode(claims.to_string())
            );
            let signature = key.sign(&rng, signed.as_bytes()).unwrap();
            format!("{signed}.{}", B64.encode(signature.as_ref()))
        };
        let bearer = |jwt: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(AUTHORIZATION, format!("Bearer {jwt}").parse().unwrap());
            headers
        };
        let user = sign(
            "JWT",
            json!({
                "aud":"training", "sub":"user:fixture", "org":"org", "ws":"workspace", "role":"member"
            }),
        );
        let headers = bearer(&user);
        assert!(!is_session(&headers));
        let Err(error) = cloud.authenticate(&headers).await else {
            panic!("bare JWT accepted")
        };
        assert_eq!(error.status, StatusCode::UNAUTHORIZED);

        let legacy = sign(
            "JWT",
            json!({
                "aud":"training", "sub":"service:inference", "ws":"workspace", "scopes":["artifacts:read"]
            }),
        );
        let oauth = sign(
            "at+jwt",
            json!({
                "aud":"https://issuer.test", "sub":"service:inference",
                "client_id":"service:inference", "scope":format!("artifacts:read resource:{WORKSPACE}:ZGVtbw")
            }),
        );
        let login = sign(
            "at+jwt",
            json!({
                "aud":"https://issuer.test", "client_id":"grad-cli", "scope":"training artifacts:read",
                "sub":"811ac169-bee2-42f0-a009-e999c9d21a53", "ws":"38e54275-71af-451e-ae62-a3725b95809d",
                "org":"694dd000-f144-4084-bfa1-4139cd7757e3"
            }),
        );
        let login = format!("grada_{login}");
        assert!(cloud.is_login(&bearer(&login)).await.unwrap());
        let route = |id| ServiceRoute::Artifact {
            workspace: WORKSPACE,
            id,
        };
        for jwt in [&legacy, &oauth, &format!("grada_{legacy}"), &login] {
            assert_eq!(
                service(Some(&cloud), &bearer(jwt), route("demo"))
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::UNAUTHORIZED
            );
        }
        let headers = bearer(&format!("grada_{oauth}"));
        assert_eq!(
            service(Some(&cloud), &headers, route("demo"))
                .await
                .unwrap(),
            "artifacts:read"
        );
        assert_eq!(
            service(Some(&cloud), &headers, route("other"))
                .await
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );
    }

    #[test]
    fn cloud_auth_pool_limits() {
        for size in [
            None,
            Some("1"),
            Some(" 5 "),
            Some(" "),
            Some("10"),
            Some("0"),
            Some("11"),
            Some("bad"),
        ] {
            let config = Cloud::read(&|key| match key {
                "GRAD_CLOUD_JWT_ISSUER" => Some("https://issuer.test".into()),
                "GRAD_CLOUD_JWKS_URL" => Some("https://issuer.test/keys".into()),
                "GRAD_CLOUD_AUTH_DATABASE_URL" => Some("postgres://localhost/unused".into()),
                "GRAD_CLOUD_AUTH_POOL_SIZE" => size.map(str::to_owned),
                _ => None,
            });
            if matches!(size, Some("0" | "11" | "bad")) {
                assert!(
                    matches!(config, Err(ServerError::Configuration(message)) if message.contains("GRAD_CLOUD_AUTH_POOL_SIZE"))
                );
            } else {
                assert!(config.is_ok());
            }
        }
    }

    #[test]
    fn only_a_direct_login_is_a_login() {
        let cloud = Cloud::read(&|key| match key {
            "GRAD_CLOUD_JWT_ISSUER" => Some("https://issuer.test".into()),
            "GRAD_CLOUD_JWKS_URL" => Some("https://issuer.test/keys".into()),
            "GRAD_CLOUD_AUTH_DATABASE_URL" => Some("postgres://localhost/unused".into()),
            _ => None,
        })
        .unwrap();
        let login = |client: &str, act: Option<&str>, scopes: &[&str]| gradiated_auth::Principal {
            subject: Subject::User(uuid::Uuid::nil()),
            client_id: client.into(),
            org: Some(uuid::Uuid::nil()),
            ws: Some(uuid::Uuid::nil()),
            scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
            act: act.map(str::to_owned),
            jti: None,
            iat: 0,
            exp: 0,
        };
        assert!(cloud.is_direct(&login("grad-cli", None, &["training"])));
        assert!(cloud.is_direct(&login(
            "gradiated-console",
            None,
            &["training", "offline_access"]
        )));
        // An MCP agent's token, another client's, a delegated one, or one
        // without the training scope cannot manage keys.
        assert!(!cloud.is_direct(&login(
            "service:mcp",
            Some("service:mcp"),
            &["training:mcp"]
        )));
        assert!(!cloud.is_direct(&login("third-party-app", None, &["training"])));
        assert!(!cloud.is_direct(&login("grad-cli", Some("service:grad"), &["training"])));
        assert!(!cloud.is_direct(&login("grad-cli", None, &["mcp"])));
        let mut service = login("grad-cli", None, &["training"]);
        service.subject = Subject::Service("service:grad".into());
        assert!(!cloud.is_direct(&service));
    }

    #[test]
    fn cloud_channels_require_trusted_origins() {
        for url in [
            "https://service.test",
            "http://127.0.0.1:8080",
            "http://billing.grad.svc",
            "http://[::1]",
            "http://billing.svc.cluster.local",
            "https://billing.test/prices?product=training",
        ] {
            assert!(base(url).is_some());
        }
        for url in [
            "http://localhost.example.com",
            "http://example.test",
            "file:///tmp/x",
            "https://u@host",
            "https://host/#frag",
        ] {
            assert!(base(url).is_none());
        }
    }
    #[test]
    fn member_scopes_cannot_elevate() {
        assert_eq!(role_scopes("admin", None, false).unwrap(), ["admin"]);
        assert!(role_scopes("other", None, false).is_err());
        assert_eq!(
            role_scopes(
                "member",
                Some(vec!["runs:read".into(), "admin".into()]),
                false
            )
            .unwrap(),
            ["runs:read"]
        );
        assert!(!role_scopes("admin", None, true)
            .unwrap()
            .contains(&"artifacts:write".to_string()));
        assert!(role_scopes("member", Some(vec![]), false)
            .unwrap()
            .contains(&"sources:read".to_string()));
    }
}
