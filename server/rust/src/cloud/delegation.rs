//! Only the MCP training delegation can migrate away from the product issuer.
use super::{unauthorized, Cloud, Result, ServerError};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use gradiated_auth::{Expected, Jwks, KeySet, Principal, Verifier};
use serde_json::Value;
use std::{io::Read, path::Path};

const ISSUER: &str = "https://auth.gradiated.svc";
const MCP: &str = "service:mcp";
const MCP_FIELDS: &[&str] = &[
    "iss",
    "aud",
    "sub",
    "ws",
    "org",
    "client_id",
    "azp",
    "act",
    "scope",
    "jti",
    "iat",
    "nbf",
    "exp",
];

pub(super) enum Delegation {
    Product,
    Compat(Verifier),
    Private(Verifier),
}

impl Delegation {
    pub(super) fn read(
        get: &impl Fn(&str) -> Option<String>,
        product: &str,
        audience: &str,
    ) -> std::result::Result<Self, ServerError> {
        if product == ISSUER {
            return Err(ServerError::Configuration(
                "Private auth cannot be the product issuer",
            ));
        }
        let mode = get("GRAD_CLOUD_MCP_ISSUER_MODE");
        let path = get("GRAD_CLOUD_MCP_JWKS_FILE");
        let enable = match mode.as_deref() {
            None | Some("off") if path.is_none() => return Ok(Self::Product),
            Some("compat") => Self::Compat,
            Some("private-only") => Self::Private,
            _ => {
                return Err(ServerError::Configuration(
                    "Invalid MCP issuer configuration",
                ))
            }
        };
        let invalid = || ServerError::Configuration("Invalid MCP public JWKS mount");
        let path = path
            .as_deref()
            .map(Path::new)
            .filter(|p| p.is_absolute())
            .ok_or_else(invalid)?;
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|file| {
                file.take(gradiated_auth::jwks::MAX_DOCUMENT_BYTES as u64 + 1)
                    .read_to_end(&mut bytes)
            })
            .map_err(|_| invalid())?;
        let keys = KeySet::parse(&bytes).map_err(|_| invalid())?;
        // Do not silently skip a private, unsupported or malformed key.
        let document: Value = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
        if document["keys"].as_array().map(Vec::len) != Some(keys.len()) {
            return Err(invalid());
        }
        let mut expected = Expected::new(ISSUER, audience);
        expected.max_lifetime_seconds = 300;
        expected.skew_seconds = 5;
        Ok(enable(Verifier::new(Jwks::with_key_set(keys), expected)))
    }
}

fn mcp(p: &Principal) -> bool {
    p.is_user()
        && p.client_id == MCP
        && p.act.as_deref() == Some(MCP)
        && p.scopes == ["training:mcp"]
}

fn payload(jwt: &str) -> Result<Value> {
    if jwt.len() > gradiated_auth::token::MAX_TOKEN_BYTES {
        return Err(unauthorized());
    }
    let encoded = jwt.split('.').nth(1).ok_or_else(unauthorized)?;
    let bytes = URL_SAFE_NO_PAD
        .decode(encoded)
        .map_err(|_| unauthorized())?;
    serde_json::from_slice(&bytes).map_err(|_| unauthorized())
}

// Neither issuer may narrow a grant in a way this workspace-only receiver
// would silently discard. Apply this only to verified MCP delegations.
fn workspace_grant(p: &Principal, claims: &Value) -> bool {
    mcp(p)
        && claims["act"]
            .as_object()
            .is_some_and(|actor| actor.len() == 1)
        && claims
            .as_object()
            .is_some_and(|fields| fields.keys().all(|key| MCP_FIELDS.contains(&key.as_str())))
        && claims.get("azp").is_none_or(|party| party == MCP)
        && claims.get("nbf").is_none_or(|value| {
            value
                .as_f64()
                .is_some_and(|start| (p.iat as f64..p.exp as f64).contains(&start))
        })
}

impl Cloud {
    pub(super) async fn verify_user(&self, jwt: &str) -> Result<Principal> {
        let claims = match &self.delegation {
            Delegation::Product => None,
            Delegation::Compat(private) | Delegation::Private(private) => {
                // Untrusted iss only selects a pinned verifier. Never retry
                // a private delegation under the product issuer.
                let claims = payload(jwt)?;
                if claims["iss"] == ISSUER {
                    let now = time::OffsetDateTime::now_utc().unix_timestamp();
                    let p = private
                        .verify(&format!("grada_{jwt}"), now)
                        .await
                        .map_err(|_| unauthorized())?;
                    if !workspace_grant(&p, &claims)
                        || claims["azp"] != MCP
                        || claims.get("nbf").is_none()
                        || p.exp <= now
                        || p.jti.as_deref().is_none_or(str::is_empty)
                    {
                        return Err(unauthorized());
                    }
                    return Ok(p);
                }
                Some(claims)
            }
        };
        let p = self.verify(jwt).await?;
        if self.is_direct(&p) || Self::is_sdk(&p) {
            return Ok(p);
        }
        if matches!(self.delegation, Delegation::Private(_)) {
            return Err(unauthorized());
        }
        let claims = match claims {
            Some(claims) => claims,
            None => payload(jwt)?,
        };
        if !workspace_grant(&p, &claims) {
            return Err(unauthorized());
        }
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::{role_scopes, Limit, ServiceRoute};
    use axum::http::{header::AUTHORIZATION, HeaderMap, StatusCode};
    use ring::{
        rand::SystemRandom,
        signature::{EcdsaKeyPair, KeyPair, ECDSA_P256_SHA256_FIXED_SIGNING},
    };
    use serde_json::json;

    const PRODUCT: &str = "https://issuer.test";
    const AUD: &str = "https://training.test";

    // Deliberately give both issuers the same key ID.
    fn key() -> (EcdsaKeyPair, String) {
        let rng = SystemRandom::new();
        let alg = &ECDSA_P256_SHA256_FIXED_SIGNING;
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(alg, &rng).unwrap();
        let pair = EcdsaKeyPair::from_pkcs8(alg, pkcs8.as_ref(), &rng).unwrap();
        let point = pair.public_key().as_ref();
        let jwks = json!({"keys":[{"kid":"test","kty":"EC","crv":"P-256",
            "x":URL_SAFE_NO_PAD.encode(&point[1..33]),"y":URL_SAFE_NO_PAD.encode(&point[33..])}]});
        (pair, jwks.to_string())
    }

    fn sign(key: &EcdsaKeyPair, claims: &Value) -> String {
        let header = URL_SAFE_NO_PAD.encode(r#"{"alg":"ES256","typ":"at+jwt","kid":"test"}"#);
        let signed = format!("{header}.{}", URL_SAFE_NO_PAD.encode(claims.to_string()));
        let signature = key.sign(&SystemRandom::new(), signed.as_bytes()).unwrap();
        format!("{signed}.{}", URL_SAFE_NO_PAD.encode(signature.as_ref()))
    }

    fn read(mode: Option<&str>, file: Option<&str>) -> std::result::Result<Cloud, ServerError> {
        Cloud::read(&|name| match name {
            "GRAD_CLOUD_JWT_ISSUER" => Some(PRODUCT.into()),
            "GRAD_CLOUD_TRAINING_AUDIENCE" => Some(AUD.into()),
            "GRAD_CLOUD_JWKS_URL" => Some("https://issuer.test/keys".into()),
            "GRAD_CLOUD_AUTH_DATABASE_URL" => Some("postgres://localhost/unused".into()),
            "GRAD_CLOUD_MCP_ISSUER_MODE" => mode.map(str::to_owned),
            "GRAD_CLOUD_MCP_JWKS_FILE" => file.map(str::to_owned),
            _ => None,
        })
    }

    #[tokio::test]
    async fn invalid_configuration_does_not_reenable_legacy_delegation() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let path = file.path().to_str();
        assert!(read(Some("off"), None).is_ok());
        assert!(read(Some("typo"), None).is_err());
        assert!(read(None, path).is_err());
        assert!(read(Some("off"), path).is_err());
        assert!(read(Some("compat"), None).is_err());
        assert!(read(Some("private-only"), Some("relative")).is_err());
        assert!(read(Some("private-only"), path).is_err());
        assert!(Delegation::read(&|_| None, ISSUER, AUD).is_err());
        let mut keys: Value = serde_json::from_str(&key().1).unwrap();
        keys["keys"]
            .as_array_mut()
            .unwrap()
            .push(json!({"kid":"unexpected","d":"invalid"}));
        std::fs::write(file.path(), keys.to_string()).unwrap();
        assert!(read(Some("compat"), path).is_err());
    }

    #[tokio::test]
    async fn only_exact_training_delegations_move_to_the_private_issuer() {
        let (product, jwks) = key();
        let (private, mounted) = key();
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), mounted).unwrap();
        let now = time::OffsetDateTime::now_utc().unix_timestamp();
        let grant = json!({"iss":ISSUER,"aud":AUD,"sub":uuid::Uuid::new_v4().to_string(),
            "org":uuid::Uuid::new_v4().to_string(),"ws":uuid::Uuid::new_v4().to_string(),"jti":uuid::Uuid::new_v4().to_string(),
            "iat":now,"nbf":now,"exp":now+300,"client_id":MCP,"azp":MCP,
            "act":{"sub":MCP},"scope":"training:mcp"});
        let delegated = sign(&private, &grant);
        let mut old = grant.clone();
        old["iss"] = json!(PRODUCT);
        // The product exchange signs iat and exp without an explicit nbf.
        old.as_object_mut().unwrap().remove("nbf");
        let mut direct = old.clone();
        direct["client_id"] = json!("grad-cli");
        direct["azp"] = json!("grad-cli");
        direct["scope"] = json!("training");
        direct.as_object_mut().unwrap().remove("act");
        let mut sdk = direct.clone();
        sdk["client_id"] = json!("grad-sdk");
        sdk["azp"] = json!("grad-sdk");
        sdk["scope"] = json!("training:sdk");
        let sdk_token = sign(&product, &sdk);
        let mut long_sdk = sdk.clone();
        long_sdk["exp"] = json!(now + 301);
        let mut long_login = direct.clone();
        long_login["exp"] = json!(now + 600);
        let mut sdk_headers = HeaderMap::new();
        sdk_headers.insert(
            AUTHORIZATION,
            format!("Bearer grada_{sdk_token}").parse().unwrap(),
        );
        let mut headers = HeaderMap::new();
        headers.insert(
            AUTHORIZATION,
            format!("Bearer grada_{delegated}").parse().unwrap(),
        );
        for mode in [None, Some("compat"), Some("private-only")] {
            let mut cloud = read(mode, mode.and_then(|_| file.path().to_str())).unwrap();
            cloud.verifier = Verifier::new(
                Jwks::with_key_set(KeySet::parse(jwks.as_bytes()).unwrap()),
                Expected::new(PRODUCT, AUD),
            );
            assert!(cloud
                .verify_user(&sign(&product, &direct))
                .await
                .unwrap()
                .act
                .is_none());
            assert!(Cloud::is_sdk(&cloud.verify_user(&sdk_token).await.unwrap()));
            assert!(!cloud.is_login(&sdk_headers).await.unwrap());
            assert!(cloud.verify_user(&sign(&product, &long_sdk)).await.is_err());
            assert!(cloud
                .verify_user(&sign(&product, &long_login))
                .await
                .is_ok());
            assert_eq!(
                cloud.verify_user(&sign(&product, &old)).await.is_ok(),
                mode != Some("private-only")
            );
            for (field, value) in [
                ("dataset_id", json!("limited")),
                ("authorization_details", json!([])),
                ("cnf", json!({})),
                ("resource", json!("dataset")),
                ("may_act", json!({"sub":MCP})),
                ("act", json!({"sub":MCP,"limit":"dataset"})),
                ("azp", json!("service:grad")),
                ("nbf", json!(now - 1)),
            ] {
                let mut restricted = old.clone();
                restricted[field] = value;
                assert_eq!(
                    cloud
                        .verify_user(&sign(&product, &restricted))
                        .await
                        .unwrap_err()
                        .status,
                    StatusCode::UNAUTHORIZED,
                    "{field}"
                );
            }
            if mode.is_none() {
                assert!(cloud.verify_user(&delegated).await.is_err());
                continue;
            }
            let user = cloud.verify_user(&delegated).await.unwrap();
            assert!(mcp(&user));
            let mut no_start = grant.clone();
            no_start.as_object_mut().unwrap().remove("nbf");
            assert!(cloud.verify_user(&sign(&private, &no_start)).await.is_err());
            let mut decimal = grant.clone();
            decimal["nbf"] = json!(now as f64);
            assert!(cloud.verify_user(&sign(&private, &decimal)).await.is_ok());
            assert_eq!(json!(user.ws.unwrap().to_string()), grant["ws"]);
            assert_eq!(json!(user.org.unwrap().to_string()), grant["org"]);
            assert!(!cloud.is_login(&headers).await.unwrap());
            assert!(!role_scopes("admin", None, Limit::Mcp)
                .unwrap()
                .iter()
                .any(|s| s == "admin"));
            assert!(cloud.verify_user(&sign(&product, &grant)).await.is_err());
            assert!(cloud.verify_user(&sign(&private, &old)).await.is_err());
            let mut fake_login = direct.clone();
            fake_login["iss"] = json!(ISSUER);
            assert!(cloud
                .verify_user(&sign(&private, &fake_login))
                .await
                .is_err());
            let service = json!({"iss":ISSUER,"aud":AUD,"sub":"service:api","client_id":"service:api",
                "iat":now,"exp":now+300,"scope":"runs:share",
                "authorization_details":[{"type":"gradiated_run","workspace_id":"ws","identifier":"id"}]});
            assert!(cloud
                .verify_service(
                    &sign(&private, &service),
                    ServiceRoute::SharedRun {
                        workspace: "ws",
                        id: "id"
                    }
                )
                .await
                .is_err());
            for (name, value) in [
                ("iss", json!("https://other.test")),
                ("aud", json!(PRODUCT)),
                ("azp", json!("service:grad")),
                ("scope", json!("training:mcp training")),
                ("act", json!({"sub":"service:grad"})),
                ("client_id", json!("service:grad")),
                ("org", Value::Null),
                ("ws", Value::Null),
                ("jti", Value::Null),
                ("nbf", json!(now + 60)),
                ("exp", json!(now + 301)),
                ("authorization_details", json!([])),
                ("cnf", json!({})),
                ("dataset_id", json!("limited")),
                ("act", json!({"sub":MCP,"limit":"dataset"})),
                ("nbf", json!(now as f64 + 0.5)),
            ] {
                let mut bad = grant.clone();
                bad[name] = value;
                assert_eq!(
                    cloud
                        .verify_user(&sign(&private, &bad))
                        .await
                        .unwrap_err()
                        .status,
                    StatusCode::UNAUTHORIZED,
                    "{name}"
                );
            }
            let mut expired = grant.clone();
            expired["iat"] = json!(now - 1);
            expired["nbf"] = json!(now - 1);
            expired["exp"] = json!(now);
            assert!(cloud.verify_user(&sign(&private, &expired)).await.is_err());
        }
    }
}
