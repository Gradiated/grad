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
    delegation: delegation::Delegation,
    deployment_exchange: Option<deployment_exchange::DeploymentExchange>,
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
            delegation: delegation::Delegation::read(get, &issuer, &audience)?,
            deployment_exchange: deployment_exchange::DeploymentExchange::read(
                get, &issuer, &audience,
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
    fn is_sdk(p: &gradiated_auth::Principal) -> bool {
        p.is_user()
            && p.client_id == "grad-sdk"
            && p.act.is_none()
            && p.scopes == ["training:sdk"]
            && (1..=300).contains(&(p.exp - p.iat))
    }
    /// Whether the request carries a direct login (see `is_direct`).
    pub(crate) async fn is_login(&self, headers: &HeaderMap) -> Result<bool> {
        let raw = token(headers)?;
        Ok(raw.kind == TokenKind::Access && self.is_direct(&self.verify_user(raw.secret).await?))
    }
    pub(crate) async fn authenticate(&self, headers: &HeaderMap) -> Result<Principal> {
        let raw = token(headers)?;
        let (row, limit) = match raw.kind {
            TokenKind::Access => {
                let p = self.verify_user(raw.secret).await?;
                let (Subject::User(user), Some(ws), Some(org)) = (&p.subject, p.ws, p.org) else {
                    return Err(unauthorized());
                };
                let row=self.db.auth_query_opt(format!("SELECT workspace_id::text,role,status,NULL::text[],'user:'||user_id::text,workspace_name FROM {}.grad_lookup_member_v1($1::text::uuid,$2::text::uuid)
                    WHERE organization_id=$3::text::uuid AND user_id=$1::text::uuid AND workspace_id=$2::text::uuid LIMIT 1",self.schema),
                    [user.to_string(),ws.to_string(),org.to_string()]).await?;
                let limit = if Self::is_sdk(&p) {
                    Limit::Sdk
                } else if p.act.is_some() {
                    Limit::Mcp
                } else {
                    Limit::None
                };
                (row, limit)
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
                    WHERE expires_at IS NULL OR expires_at>statement_timestamp() LIMIT 1",self.schema),[digest]).await?,Limit::None)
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
enum Limit {
    None,
    Mcp,
    Sdk,
}

fn role_scopes(role: &str, requested: Option<Vec<String>>, limit: Limit) -> Result<Vec<String>> {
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
    let allowed = match limit {
        Limit::Mcp => Some(&member[..5]),
        Limit::Sdk => Some(&member[..6]),
        Limit::None => None,
    };
    if let Some(scopes) = allowed {
        return Ok(scopes.iter().map(|s| s.to_string()).collect());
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
    SharedRun { workspace: &'a str, id: &'a str },
}

fn forbidden_scope() -> Problem {
    Problem::new(
        StatusCode::FORBIDDEN,
        "forbidden",
        "Forbidden",
        "The service grant does not authorize this request.",
    )
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Resource {
    workspace_id: String,
    identifier: String,
}

#[derive(serde::Deserialize)]
#[serde(tag = "type")]
enum AuthorizationDetail {
    #[serde(rename = "gradiated_artifact")]
    Artifact(Resource),
    #[serde(rename = "gradiated_integration")]
    Integration(Resource),
    #[serde(rename = "gradiated_run")]
    Run(Resource),
}

#[derive(serde::Deserialize)]
struct ServiceClaims {
    #[serde(deserialize_with = "one_authorization")]
    authorization_details: AuthorizationDetail,
}

fn one_authorization<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<AuthorizationDetail, D::Error> {
    // Serde also accepts positional arrays for tagged records. Require a JSON
    // object and pass its entries directly to the typed decoder so duplicate
    // keys are rejected instead of being overwritten in a map.
    struct Object(AuthorizationDetail);
    impl<'de> serde::Deserialize<'de> for Object {
        fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            struct Visitor;
            impl<'de> serde::de::Visitor<'de> for Visitor {
                type Value = Object;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("one authorization detail object")
                }
                fn visit_map<M: serde::de::MapAccess<'de>>(
                    self,
                    map: M,
                ) -> std::result::Result<Object, M::Error> {
                    serde::Deserialize::deserialize(serde::de::value::MapAccessDeserializer::new(
                        map,
                    ))
                    .map(Object)
                }
            }
            d.deserialize_map(Visitor)
        }
    }

    let [Object(detail)] = serde::Deserialize::deserialize(d)?;
    Ok(detail)
}

impl Cloud {
    async fn verify_service(&self, jwt: &str, route: ServiceRoute<'_>) -> Result<&'static str> {
        use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};

        let principal = self.verify(jwt).await?;
        service_identity(&principal)?;

        // Principal omits RFC 9396 details. Read only the payload of the
        // exact token whose signature, issuer and audience were just verified.
        let payload = jwt.split('.').nth(1).ok_or_else(unauthorized)?;
        let bytes = URL_SAFE_NO_PAD
            .decode(payload)
            .map_err(|_| unauthorized())?;
        let claims: ServiceClaims =
            serde_json::from_slice(&bytes).map_err(|_| forbidden_scope())?;

        service_scope(&principal, &claims.authorization_details, route)
    }
}

fn service_identity(p: &gradiated_auth::Principal) -> Result<()> {
    if !matches!(p.subject, Subject::Service(_))
        || p.act.is_some()
        || p.ws.is_some()
        || p.org.is_some()
        || p.subject.sub() != p.client_id
    {
        return Err(unauthorized());
    }
    Ok(())
}

fn service_scope(
    p: &gradiated_auth::Principal,
    detail: &AuthorizationDetail,
    route: ServiceRoute<'_>,
) -> Result<&'static str> {
    let [operation] = p.scopes.as_slice() else {
        return Err(forbidden_scope());
    };

    use AuthorizationDetail::{Artifact, Integration, Run};
    let (resource, ws, id, operation) =
        match (route, detail, operation.as_str(), p.client_id.as_str()) {
            (
                ServiceRoute::Artifact { workspace, id },
                Artifact(resource),
                "artifacts:read",
                "service:inference",
            ) => (resource, workspace, id, "artifacts:read"),
            (
                ServiceRoute::Artifact { workspace, id },
                Artifact(resource),
                "artifacts:pin",
                "service:inference",
            ) => (resource, workspace, id, "artifacts:pin"),
            (
                ServiceRoute::IntegrationUsage { workspace, id },
                Integration(resource),
                "integrations:usage",
                "service:api",
            ) => (resource, workspace, id, "integrations:usage"),
            (
                ServiceRoute::IntegrationRotated { workspace, id },
                Integration(resource),
                "integrations:rotated",
                "service:api",
            ) => (resource, workspace, id, "integrations:rotated"),
            (
                ServiceRoute::SharedRun { workspace, id },
                Run(resource),
                "runs:share",
                "service:api",
            ) => (resource, workspace, id, "runs:share"),
            _ => return Err(forbidden_scope()),
        };

    // Axum already decoded the path. Do not decode again or normalize a reference.
    if resource.workspace_id != ws
        || !uuid::Uuid::parse_str(ws).is_ok_and(|uuid| uuid.hyphenated().to_string() == ws)
        || id.is_empty()
        || resource.identifier != id
    {
        return Err(forbidden_scope());
    }

    Ok(operation)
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
    cloud.verify_service(raw.secret, route).await
}

mod delegation;
mod deployment_exchange;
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

    fn resource(id: &str) -> Resource {
        Resource {
            workspace_id: WORKSPACE.into(),
            identifier: id.into(),
        }
    }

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
        let detail = AuthorizationDetail::Artifact(resource("demo@latest"));
        let read = service_principal("inference", &["artifacts:read"]);
        assert_eq!(
            service_scope(&read, &detail, artifact("demo@latest")).unwrap(),
            "artifacts:read"
        );
        let pin = service_principal("inference", &["artifacts:pin"]);
        assert_eq!(
            service_scope(&pin, &detail, artifact("demo@latest")).unwrap(),
            "artifacts:pin"
        );
        for principal in [&read, &pin] {
            for id in ["demo%40latest", "demo@other", "Demo@latest"] {
                assert!(service_scope(principal, &detail, artifact(id)).is_err());
            }
            assert!(service_scope(
                principal,
                &detail,
                ServiceRoute::Artifact {
                    workspace: "38e54275-71af-451e-ae62-a3725b95809e",
                    id: "demo@latest"
                }
            )
            .is_err());
        }
        let old_scope = "resource:38e54275-71af-451e-ae62-a3725b95809d:ZGVtb0BsYXRlc3Q";
        for scopes in [
            vec![],
            vec!["artifacts:read", old_scope],
            vec!["artifacts:pin", "artifacts:read"],
            vec!["artifacts:read", "artifacts:read"],
            vec!["integrations:usage"],
        ] {
            let principal = service_principal("inference", &scopes);
            assert_eq!(
                service_scope(&principal, &detail, artifact("demo@latest"))
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
        }
        let wrong_client = service_principal("api", &["artifacts:pin"]);
        assert!(service_scope(&wrong_client, &detail, artifact("demo@latest")).is_err());
        let mismatch = gradiated_auth::Principal {
            client_id: "service:inference".into(),
            ..wrong_client
        };
        assert_eq!(
            service_identity(&mismatch).unwrap_err().status,
            StatusCode::UNAUTHORIZED
        );
    }

    #[test]
    fn callbacks_check_the_operation_service_and_integration() {
        let detail = AuthorizationDetail::Integration(resource("int_a"));
        let usage = || ServiceRoute::IntegrationUsage {
            workspace: WORKSPACE,
            id: "int_a",
        };
        let rotated = || ServiceRoute::IntegrationRotated {
            workspace: WORKSPACE,
            id: "int_a",
        };
        let read = service_principal("api", &["integrations:usage"]);
        let notify = service_principal("api", &["integrations:rotated"]);
        assert!(service_scope(&read, &detail, usage()).is_ok());
        assert!(service_scope(&notify, &detail, rotated()).is_ok());
        assert!(service_scope(&read, &detail, rotated()).is_err());
        assert!(service_scope(&notify, &detail, usage()).is_err());
        assert!(service_scope(
            &notify,
            &detail,
            ServiceRoute::IntegrationRotated {
                workspace: WORKSPACE,
                id: "int_b"
            }
        )
        .is_err());
        let other = service_principal("inference", &["integrations:usage"]);
        assert!(service_scope(&other, &detail, usage()).is_err());
        let mismatch = gradiated_auth::Principal {
            client_id: "service:api".into(),
            ..other
        };
        assert_eq!(
            service_identity(&mismatch).unwrap_err().status,
            StatusCode::UNAUTHORIZED
        );

        let share = service_principal("api", &["runs:share"]);
        let artifact = AuthorizationDetail::Artifact(resource("int_a"));
        assert!(service_scope(&read, &artifact, usage()).is_err());
        assert!(service_scope(&share, &detail, usage()).is_err());
    }

    #[test]
    fn shared_runs_require_the_api_and_only_the_share_scope() {
        let detail = AuthorizationDetail::Run(resource("trn_demo"));
        let shared = |p: &gradiated_auth::Principal| {
            service_identity(p)?;
            service_scope(
                p,
                &detail,
                ServiceRoute::SharedRun {
                    workspace: WORKSPACE,
                    id: "trn_demo",
                },
            )
        };
        let mut caller = service_principal("api", &["runs:share"]);
        assert_eq!(shared(&caller).unwrap(), "runs:share");
        for invalid in [
            service_principal("inference", &["runs:share"]),
            service_principal("api", &["runs:share", "other:read"]),
            service_principal("api", &["runs:read"]),
        ] {
            assert_eq!(shared(&invalid).unwrap_err().status, StatusCode::FORBIDDEN);
        }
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

    #[test]
    fn authorization_details_reject_duplicate_keys() {
        for payload in [
            r#"{"authorization_details":[{"type":"gradiated_artifact","workspace_id":"ws","identifier":"a","identifier":"b"}]}"#,
            r#"{"authorization_details":[{"type":"gradiated_artifact","type":"gradiated_integration","workspace_id":"ws","identifier":"a"}]}"#,
            r#"{"authorization_details":[{"type":"gradiated_artifact","workspace_id":"ws","identifier":"a"}],"authorization_details":[{"type":"gradiated_artifact","workspace_id":"ws","identifier":"b"}]}"#,
        ] {
            assert!(serde_json::from_str::<ServiceClaims>(payload).is_err());
        }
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
                "client_id":"service:inference", "scope":"artifacts:read",
                "authorization_details":[{"type":"gradiated_artifact", "workspace_id":WORKSPACE, "identifier":"demo"}]
            }),
        );
        let login_claims = json!({
            "aud":"https://issuer.test", "client_id":"grad-cli", "scope":"training artifacts:read",
            "sub":"811ac169-bee2-42f0-a009-e999c9d21a53", "ws":"38e54275-71af-451e-ae62-a3725b95809d",
            "org":"694dd000-f144-4084-bfa1-4139cd7757e3"
        });
        let login = sign("at+jwt", login_claims.clone());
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
        let service_claims = json!({
            "aud":"https://issuer.test", "sub":"service:inference",
            "client_id":"service:inference", "scope":"artifacts:read"
        });
        let detail =
            json!({"type":"gradiated_artifact", "workspace_id":WORKSPACE, "identifier":"demo"});
        let signed_headers = |claims| bearer(&format!("grada_{}", sign("at+jwt", claims)));

        // Invalid identities take precedence even when the grant is malformed.
        let mut mismatch = service_claims.clone();
        mismatch["sub"] = json!("service:api");
        for mut invalid in [mismatch, login_claims] {
            invalid["authorization_details"] = json!(null);
            assert_eq!(
                service(Some(&cloud), &signed_headers(invalid), route("demo"))
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::UNAUTHORIZED
            );
        }

        let share = json!({
            "aud":"https://issuer.test", "sub":"service:api",
            "client_id":"service:api", "scope":"runs:share"
        });
        let shared = |workspace, id| ServiceRoute::SharedRun { workspace, id };
        let mut bound = share.clone();
        bound["authorization_details"] = json!([{
            "type":"gradiated_run", "workspace_id":WORKSPACE, "identifier":"run_demo"
        }]);
        let headers = signed_headers(bound.clone());
        assert_eq!(
            service(Some(&cloud), &headers, shared(WORKSPACE, "run_demo"))
                .await
                .unwrap(),
            "runs:share"
        );
        for other in [
            shared("38e54275-71af-451e-ae62-a3725b95809e", "run_demo"),
            shared(WORKSPACE, "run_other"),
            shared(WORKSPACE, "trn_demo"),
            route("run_demo"),
        ] {
            assert_eq!(
                service(Some(&cloud), &headers, other)
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
        }
        let mut wrong_type = bound.clone();
        wrong_type["authorization_details"][0]["type"] = json!("gradiated_artifact");
        for invalid in [share, wrong_type] {
            assert_eq!(
                service(
                    Some(&cloud),
                    &signed_headers(invalid),
                    shared(WORKSPACE, "run_demo")
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
        }
        bound["client_id"] = json!("product-api");
        assert_eq!(
            service(
                Some(&cloud),
                &signed_headers(bound),
                shared(WORKSPACE, "run_demo")
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::UNAUTHORIZED
        );

        let missing = signed_headers(service_claims.clone());
        assert_eq!(
            service(Some(&cloud), &missing, route("demo"))
                .await
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );
        for (i, details) in [
            json!(null),
            json!([]),
            detail.clone(),
            json!([detail, detail]),
            json!([["gradiated_artifact", WORKSPACE, "demo"]]),
            json!([{"type":"gradiated_integration", "workspace_id":WORKSPACE, "identifier":"demo"}]),
            json!([{"type":"other", "workspace_id":WORKSPACE, "identifier":"demo"}]),
            json!([{"type":"gradiated_artifact", "workspace_id":WORKSPACE, "identifier":"demo", "extra":true}]),
            json!([{"type":"gradiated_artifact", "workspace_id":WORKSPACE}]),
            json!([{"type":"gradiated_artifact", "workspace_id":WORKSPACE.to_uppercase(), "identifier":"demo"}]),
        ].into_iter().enumerate() {
            let mut claims = service_claims.clone();
            claims["authorization_details"] = details;
            assert_eq!(
                service(Some(&cloud), &signed_headers(claims), route("demo"))
                    .await
                    .err().map(|error| error.status),
                Some(StatusCode::FORBIDDEN),
                "invalid authorization_details case {i}"
            );
        }

        let mut claims = service_claims;
        claims["authorization_details"] = json!([detail]);
        claims["aud"] = json!("https://other.example");
        assert_eq!(
            service(Some(&cloud), &signed_headers(claims), route("demo"))
                .await
                .unwrap_err()
                .status,
            StatusCode::UNAUTHORIZED
        );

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
            exp: 300,
        };
        assert!(cloud.is_direct(&login("grad-cli", None, &["training"])));
        let sdk = login("grad-sdk", None, &["training:sdk"]);
        assert!(Cloud::is_sdk(&sdk));
        assert!(!cloud.is_direct(&sdk));
        assert!(!Cloud::is_sdk(&login("grad-cli", None, &["training:sdk"])));
        assert!(!Cloud::is_sdk(&login(
            "grad-sdk",
            Some("service:mcp"),
            &["training:sdk"]
        )));
        assert!(!Cloud::is_sdk(&login(
            "grad-sdk",
            None,
            &["training:sdk", "training"]
        )));
        let allowed = role_scopes("admin", None, Limit::Sdk).unwrap();
        assert_eq!(
            allowed,
            [
                "datasets:read",
                "datasets:write",
                "runs:read",
                "runs:write",
                "artifacts:read",
                "artifacts:write"
            ]
        );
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
        assert_eq!(role_scopes("admin", None, Limit::None).unwrap(), ["admin"]);
        assert!(role_scopes("other", None, Limit::None).is_err());
        assert_eq!(
            role_scopes(
                "member",
                Some(vec!["runs:read".into(), "admin".into()]),
                Limit::None
            )
            .unwrap(),
            ["runs:read"]
        );
        assert!(!role_scopes("admin", None, Limit::Mcp)
            .unwrap()
            .contains(&"artifacts:write".to_string()));
        assert!(role_scopes("member", Some(vec![]), Limit::None)
            .unwrap()
            .contains(&"sources:read".to_string()));
    }
}
