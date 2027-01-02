//! An isolated product auth schema, ephemeral ES256 issuer and OAuth exchanges.
use super::{reply, Reply, ORG_ID, ORG_SLUG};
use crate::Result;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD as B64, Engine};
use ring::{
    rand::SystemRandom,
    signature::{
        EcdsaKeyPair, KeyPair, UnparsedPublicKey, ECDSA_P256_SHA256_FIXED,
        ECDSA_P256_SHA256_FIXED_SIGNING,
    },
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use tokio_postgres::Client;
use uuid::Uuid;

pub(super) struct Directory {
    db: Client,
    pub schema: String,
}

impl Directory {
    pub async fn new(database_url: &str) -> Result<Self> {
        let (db, connection) = tokio_postgres::connect(database_url, tokio_postgres::NoTls).await?;
        tokio::spawn(async move {
            if let Err(error) = connection.await {
                eprintln!("Cloud fixture database disconnected: {error}");
            }
        });
        let schema = format!("fake_product_{}", Uuid::new_v4().simple());
        db.batch_execute(&format!(r#"
            CREATE SCHEMA {schema};
            CREATE TABLE {schema}.api_keys (
                digest bytea PRIMARY KEY, id uuid NOT NULL, org_id uuid NOT NULL,
                org_slug text NOT NULL, workspace_id uuid NOT NULL, user_id uuid NOT NULL,
                role text NOT NULL, status text NOT NULL, scopes text[], expires_at timestamptz);
            CREATE TABLE {schema}.members (
                user_id uuid NOT NULL, workspace_id uuid NOT NULL, organization_id uuid NOT NULL,
                organization_slug text NOT NULL, workspace_name text, role text NOT NULL,
                status text NOT NULL, PRIMARY KEY (user_id, workspace_id));
            CREATE FUNCTION {schema}.grad_lookup_member_v1(uuid, uuid)
            RETURNS SETOF {schema}.members LANGUAGE sql STABLE STRICT AS $$
                SELECT * FROM {schema}.members WHERE user_id = $1 AND workspace_id = $2
            $$;
            CREATE FUNCTION {schema}.grad_lookup_key_v1(bytea)
            RETURNS TABLE(api_key_id uuid, workspace_id uuid, org_id uuid, org_slug text,
                          user_id uuid, actor text, role text, status text, scopes text[], expires_at timestamptz)
            LANGUAGE sql STABLE STRICT AS $$
                SELECT k.id, k.workspace_id, k.org_id, k.org_slug, k.user_id,
                       'key:' || k.id, k.role, k.status, k.scopes, k.expires_at
                FROM {schema}.api_keys AS k WHERE k.digest = $1
            $$;
        "#)).await?;
        Ok(Self { db, schema })
    }

    pub async fn close(&self) {
        if let Err(error) = self
            .db
            .batch_execute(&format!("DROP SCHEMA IF EXISTS {} CASCADE", self.schema))
            .await
        {
            eprintln!("Could not remove Cloud fixture schema: {error}");
        }
    }

    pub async fn key(&self, body: &Value) -> Result<()> {
        let digest = Sha256::digest(body["token"].as_str().ok_or("missing token")?).to_vec();
        let schema = &self.schema;
        if body["remove"] == true {
            self.db
                .execute(
                    &format!("DELETE FROM {schema}.api_keys WHERE digest = $1"),
                    &[&digest],
                )
                .await?;
            return Ok(());
        }
        let scopes: Option<Vec<String>> = serde_json::from_value(body["scopes"].clone())?;
        self.db.execute(&format!(
            "INSERT INTO {schema}.api_keys VALUES
             ($1, gen_random_uuid(), $2::text::uuid, $3, $4::text::uuid, gen_random_uuid(), $5, $6, $7, $8::text::timestamptz)
             ON CONFLICT (digest) DO UPDATE SET workspace_id = EXCLUDED.workspace_id,
                role = EXCLUDED.role, status = EXCLUDED.status, scopes = EXCLUDED.scopes,
                expires_at = EXCLUDED.expires_at"),
            &[&digest, &ORG_ID, &body["organization_slug"].as_str().unwrap_or(ORG_SLUG),
              &body["workspace_id"].as_str(), &body["role"].as_str().unwrap_or("admin"),
              &body["status"].as_str().unwrap_or("active"), &scopes, &body["expires_at"].as_str()]
        ).await?;
        Ok(())
    }

    pub async fn role(&self, user: &str, workspace: &str) -> Result<Option<String>> {
        let row = self
            .db
            .query_opt(
                &format!(
                    "SELECT role FROM {}.members WHERE user_id = $1::text::uuid AND workspace_id = $2::text::uuid",
                    self.schema
                ),
                &[&user, &workspace],
            )
            .await?;
        Ok(row.map(|r| r.get(0)))
    }

    pub async fn member(&self, workspace: &str, role: &str) -> Result<String> {
        let user = Uuid::new_v4().to_string();
        self.db.execute(&format!(
            "INSERT INTO {}.members VALUES ($1::text::uuid, $2::text::uuid, $3::text::uuid, $4, NULL, $5, 'active')", self.schema),
            &[&user, &workspace, &ORG_ID, &ORG_SLUG, &role]).await?;
        Ok(user)
    }
}

pub(super) struct Issuer {
    url: String,
    internal: String,
    kid: String,
    key: EcdsaKeyPair,
    pub assertion: String,
}

const SERVICE: &str = "service:grad";
const ACCESS_TOKEN: &str = "urn:ietf:params:oauth:token-type:access_token";

fn now() -> i64 {
    OffsetDateTime::now_utc().unix_timestamp()
}

impl Issuer {
    pub fn new(url: &str) -> Result<Self> {
        let rng = SystemRandom::new();
        let key = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, &rng)
            .map_err(|_| "fixture signing key generation failed")?;
        let key = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, key.as_ref(), &rng)
            .map_err(|_| "invalid fixture signing key")?;
        Ok(Self {
            url: url.into(),
            internal: format!("{url}/internal"),
            kid: Uuid::new_v4().to_string(),
            key,
            assertion: Uuid::new_v4().to_string(),
        })
    }

    pub fn jwks(&self) -> Value {
        let point = self.key.public_key().as_ref();
        json!({"keys":[{"alg":"ES256", "kid":self.kid, "kty":"EC", "crv":"P-256", "use":"sig",
                        "x":B64.encode(&point[1..33]), "y":B64.encode(&point[33..])}]})
    }

    fn sign(&self, kind: &str, claims: Value) -> Result<String> {
        let header = json!({"typ":kind, "kid":self.kid, "alg":"ES256"});
        let data = format!(
            "{}.{}",
            B64.encode(header.to_string()),
            B64.encode(claims.to_string())
        );
        let signature = self
            .key
            .sign(&SystemRandom::new(), data.as_bytes())
            .map_err(|_| "fixture token signing failed")?;
        Ok(format!("{data}.{}", B64.encode(signature)))
    }

    pub fn legacy(&self, workspace: &str, scopes: &[&str]) -> Result<String> {
        let issued = now();
        self.sign("JWT", json!({"iss":self.url, "aud":"training", "iat":issued, "exp":issued+300,
            "jti":Uuid::new_v4().to_string(), "sub":"service:inference", "ws":workspace, "org":ORG_ID, "scopes":scopes}))
    }

    pub fn access(&self, client: &str, scope: &str, mut claims: Value) -> Result<String> {
        let issued = now();
        claims["iss"] = json!(self.url);
        if claims["aud"].is_null() {
            claims["aud"] = json!(self.url);
        }
        if claims["exp"].is_null() {
            claims["exp"] = json!(issued + 600);
        }
        claims["iat"] = json!(issued);
        claims["jti"] = json!(Uuid::new_v4().to_string());
        claims["client_id"] = json!(client);
        claims["azp"] = json!(client);
        claims["scope"] = json!(scope);
        Ok(format!("grada_{}", self.sign("at+jwt", claims)?))
    }

    fn verify(&self, token: &str) -> Option<Value> {
        let raw = token.strip_prefix("grada_").unwrap_or(token);
        let (data, signature) = raw.rsplit_once('.')?;
        let (header, claims) = data.split_once('.')?;
        let header: Value = serde_json::from_slice(&B64.decode(header).ok()?).ok()?;
        if header["typ"] != "at+jwt" || header["kid"] != self.kid || header["alg"] != "ES256" {
            return None;
        }
        UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, self.key.public_key().as_ref())
            .verify(data.as_bytes(), &B64.decode(signature).ok()?)
            .ok()?;
        let claims: Value = serde_json::from_slice(&B64.decode(claims).ok()?).ok()?;
        (claims["iss"] == self.url && claims["exp"].as_i64()? > now()).then_some(claims)
    }

    pub fn internal_claims(&self, bearer: &str) -> Option<Value> {
        let claims = self.verify(bearer.strip_prefix("grada_")?)?;
        (claims["aud"] == self.internal).then_some(claims)
    }

    pub fn exchange(&self, body: &[u8]) -> Result<Reply> {
        let form: std::collections::HashMap<_, _> = url::form_urlencoded::parse(body).collect();
        let get = |k: &str| form.get(k).map(|s| s.as_ref()).unwrap_or_default();
        let error = |reason: &str| {
            Ok(reply(
                if reason == "invalid_client" { 401 } else { 400 },
                json!({"error":reason, "error_description":format!("fake: {reason}")}),
            ))
        };
        if get("client_id") != SERVICE
            || get("client_assertion_type")
                != "urn:gradiated:params:oauth:client-assertion-type:kubernetes-service-account"
            || get("client_assertion") != self.assertion
        {
            return error("invalid_client");
        }
        if get("resource") != self.internal {
            return error("invalid_target");
        }
        let scope = get("scope");
        let mut response = json!({"token_type":"Bearer", "expires_in":600, "scope":scope});
        let claims = match get("grant_type") {
            "client_credentials" => {
                if !matches!(
                    scope,
                    "billing:check"
                        | "billing:usage"
                        | "billing:prices"
                        | "integrations:resolve"
                        | "evals:versions"
                        | "traces:pull"
                ) {
                    return error("invalid_scope");
                }
                json!({"sub":SERVICE, "aud":self.internal})
            }
            "urn:ietf:params:oauth:grant-type:token-exchange" => {
                if get("subject_token_type") != ACCESS_TOKEN {
                    return error("invalid_request");
                }
                let Some(subject) = self.verify(get("subject_token")) else {
                    return error("invalid_grant");
                };
                if subject["aud"] != self.url
                    || !subject["scope"].as_str().is_some_and(|scopes| {
                        scopes
                            .split_ascii_whitespace()
                            .any(|scope| scope == "training")
                    })
                    || !subject["ws"].is_string()
                    || subject.get("act").is_some()
                    || !matches!(
                        subject["client_id"].as_str(),
                        Some("grad-cli" | "gradiated-console")
                    )
                {
                    return error("invalid_grant");
                }
                if scope != "playground:issue"
                    && (scope.trim().is_empty()
                        || !scope
                            .split_whitespace()
                            .all(|s| matches!(s, "models:deploy" | "models:read" | "keys:manage")))
                {
                    return error("invalid_scope");
                }
                let issued = now();
                let exp = subject["exp"]
                    .as_i64()
                    .unwrap_or_default()
                    .min(issued + 300);
                response["expires_in"] = json!(exp - issued);
                response["issued_token_type"] = json!(ACCESS_TOKEN);
                json!({"sub":subject["sub"], "org":subject["org"], "ws":subject["ws"], "act":{"sub":SERVICE}, "aud":self.internal, "exp":exp})
            }
            _ => return error("unsupported_grant_type"),
        };
        response["access_token"] = json!(self.access(SERVICE, scope, claims)?);
        Ok(reply(200, response))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::{authorized, deploy::Deployments};
    use axum::http::Method;

    fn delegated_exchange(issuer: &Issuer, login: &str, scope: &str) -> Result<Reply> {
        let subject = issuer.access(
            "grad-cli",
            login,
            json!({"sub":"user", "ws":"a", "org":ORG_ID}),
        )?;
        let form = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs([
                ("client_id", SERVICE),
                (
                    "client_assertion_type",
                    "urn:gradiated:params:oauth:client-assertion-type:kubernetes-service-account",
                ),
                ("client_assertion", issuer.assertion.as_str()),
                (
                    "grant_type",
                    "urn:ietf:params:oauth:grant-type:token-exchange",
                ),
                ("resource", issuer.internal.as_str()),
                ("subject_token_type", ACCESS_TOKEN),
                ("subject_token", subject.as_str()),
                ("scope", scope),
            ])
            .finish();
        issuer.exchange(form.as_bytes())
    }

    fn delegated_claims(scope: &str) -> Result<Value> {
        let issuer = Issuer::new("http://fixture.local")?;
        let (status, axum::Json(response)) = delegated_exchange(&issuer, "training", scope)?;
        assert_eq!(status, 200);
        let token = response["access_token"].as_str().expect("access token");
        Ok(issuer.internal_claims(token).expect("delegation"))
    }

    #[test]
    fn playground_exchange_requires_training_and_a_single_requested_scope() -> Result<()> {
        let issuer = Issuer::new("http://fixture.local")?;
        for (login, scope, error) in [
            ("inference", "playground:issue", "invalid_grant"),
            ("training", "models:read playground:issue", "invalid_scope"),
        ] {
            let (status, axum::Json(response)) = delegated_exchange(&issuer, login, scope)?;
            assert_eq!(status, 400);
            assert_eq!(response["error"], error);
        }
        Ok(())
    }

    #[test]
    fn playground_issuance_is_workspace_bound_and_separate_from_models() -> Result<()> {
        let mut deployments = Deployments::default();
        let route = "a/playground-credentials";
        for scope in ["models:read", "models:deploy"] {
            let claims = delegated_claims(scope)?;
            assert_eq!(
                deployments
                    .handle(&Method::POST, route, Some(claims), &Value::Null)
                    .0,
                403
            );
        }
        let claims = delegated_claims("playground:issue")?;
        assert!(!authorized("/api/internal/v1/billing/check", Some(&claims)));
        let mut status = |method, path| {
            deployments
                .handle(&method, path, Some(claims.clone()), &Value::Null)
                .0
        };
        assert_eq!(status(Method::POST, route), 201);
        assert_eq!(status(Method::POST, "b/playground-credentials"), 404);
        assert_eq!(status(Method::GET, "a/member"), 403);
        assert_eq!(status(Method::POST, "a/models/support/versions"), 403);
        Ok(())
    }

    #[test]
    fn delegated_users_can_publish_only_in_their_workspace() -> Result<()> {
        let claims = delegated_claims("models:deploy")?;
        assert!(!authorized("/api/internal/v1/billing/check", Some(&claims)));
        let mut deployments = Deployments::default();
        let artifact = json!({"artifact":"support@1"});
        let mut publish = |route| {
            deployments
                .handle(&Method::POST, route, Some(claims.clone()), &artifact)
                .0
        };
        assert_eq!(publish("b/models/support/versions"), 404);
        assert_eq!(publish("a/models/support/versions"), 201);
        assert_eq!(publish("a/models/support/versions"), 200);
        Ok(())
    }
}
