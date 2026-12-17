use super::{decrypt, encrypt, unavailable, Keys, Result, Sealed};
use aws_config::{retry::RetryConfig, timeout::TimeoutConfig, BehaviorVersion};
use aws_sdk_kms::{config::Region, primitives::Blob, types::DataKeySpec, Client};
use grad_store::Store;
use std::{collections::HashMap, time::Duration};
use tokio::sync::OnceCell;
use zeroize::Zeroizing;

pub(super) async fn client() -> Result<&'static Client> {
    static CLIENT: OnceCell<Client> = OnceCell::const_new();
    tokio::time::timeout(
        Duration::from_secs(15),
        CLIENT.get_or_init(|| async {
            let mut loader = aws_config::defaults(BehaviorVersion::latest())
                .retry_config(RetryConfig::standard().with_max_attempts(3))
                .timeout_config(
                    TimeoutConfig::builder()
                        .operation_timeout(Duration::from_secs(15))
                        .build(),
                );
            if let Ok(region) = std::env::var("S3_REGION") {
                loader = loader.region(Region::new(region));
            }
            Client::new(&loader.load().await)
        }),
    )
    .await
    .map_err(|_| unavailable())
}

fn context(ws: &str, name: &str) -> HashMap<String, String> {
    HashMap::from([
        ("grad_workspace".into(), ws.into()),
        ("grad_secret".into(), name.into()),
    ])
}

fn wrapped(blob: Option<Blob>) -> Result<Vec<u8>> {
    blob.map(Blob::into_inner)
        .filter(|v| !v.is_empty())
        .ok_or_else(unavailable)
}

pub(super) async fn seal(
    client: &Client,
    id: &str,
    ws: &str,
    name: &str,
    value: &str,
) -> Result<Sealed> {
    let out = client
        .generate_data_key()
        .key_id(id)
        .key_spec(DataKeySpec::Aes256)
        .set_encryption_context(Some(context(ws, name)))
        .send()
        .await
        .map_err(|_| unavailable())?;
    let key = Zeroizing::new(out.plaintext.ok_or_else(unavailable)?.into_inner());
    let mut sealed = encrypt(
        ws,
        name,
        value,
        key.as_slice().try_into().map_err(|_| unavailable())?,
    )?;
    sealed.key_id = format!("kms:{id}");
    sealed.wrapped_key = Some(wrapped(out.ciphertext_blob)?);
    Ok(sealed)
}

pub(super) async fn open(client: &Client, ws: &str, name: &str, s: &Sealed) -> Result<String> {
    let blob = s.wrapped_key.as_ref().ok_or_else(unavailable)?;
    let out = client
        .decrypt()
        .ciphertext_blob(Blob::new(blob.clone()))
        .set_encryption_context(Some(context(ws, name)))
        .send()
        .await
        .map_err(|_| unavailable())?;
    let key = Zeroizing::new(out.plaintext.ok_or_else(unavailable)?.into_inner());
    decrypt(
        ws,
        name,
        s,
        key.as_slice().try_into().map_err(|_| unavailable())?,
    )
}

async fn reseal(
    client: &Client,
    keys: &Keys,
    id: &str,
    ws: &str,
    name: &str,
    s: &Sealed,
) -> Result<Sealed> {
    if !s.key_id.starts_with("kms:") {
        let value = Zeroizing::new(keys.open_local(ws, name, s)?);
        return seal(client, id, ws, name, &value).await;
    }
    let blob = s.wrapped_key.as_ref().ok_or_else(unavailable)?;
    let out = client
        .re_encrypt()
        .ciphertext_blob(Blob::new(blob.clone()))
        .destination_key_id(id)
        .set_source_encryption_context(Some(context(ws, name)))
        .set_destination_encryption_context(Some(context(ws, name)))
        .send()
        .await
        .map_err(|_| unavailable())?;
    Ok(Sealed {
        key_id: format!("kms:{id}"),
        wrapped_key: Some(wrapped(out.ciphertext_blob)?),
        nonce: s.nonce.clone(),
        ciphertext: s.ciphertext.clone(),
    })
}

pub(super) async fn rotate(store: Store, keys: Keys) {
    let Some(id) = &keys.kms else { return };
    let current = format!("kms:{id}");
    let mut cursor = String::new();
    const BATCH: i64 = 100;
    loop {
        match store.secrets_for_rotation(&current, &cursor, BATCH).await {
            Ok(rows) => {
                cursor = if rows.len() == BATCH as usize {
                    rows.last().unwrap().id.clone()
                } else {
                    String::new()
                };
                for row in rows {
                    let result: Result<()> = async {
                        let next = reseal(
                            client().await?,
                            &keys,
                            id,
                            &row.workspace,
                            &row.name,
                            &row.sealed,
                        )
                        .await?;
                        store.replace_sealed(&row, &next).await?;
                        Ok(())
                    }
                    .await;
                    if result.is_err() {
                        eprintln!("Integration credential rotation failed. Retrying next pass.");
                    }
                }
            }
            Err(_) => eprintln!(
                "Could not list integration credentials for rotation. Retrying next pass."
            ),
        }
        tokio::time::sleep(Duration::from_secs(30)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aws_sdk_kms::config::{Builder, Credentials};
    use axum::{body::Bytes, http::HeaderMap, routing::post, Json, Router};
    use base64::{engine::general_purpose::STANDARD, Engine};
    use serde_json::{json, Value};

    async fn fake(headers: HeaderMap, body: Bytes) -> Json<Value> {
        let request: Value = serde_json::from_slice(&body).unwrap();
        let ctx = json!({"grad_workspace":"workspace","grad_secret":"integration:demo"});
        let data = STANDARD.encode([9; 32]);
        Json(match headers["x-amz-target"].to_str().unwrap() {
            "TrentService.GenerateDataKey" => {
                assert_eq!(request["KeySpec"], "AES_256");
                assert_eq!(request["EncryptionContext"], ctx);
                assert_eq!(request["KeyId"], "alias/current");
                json!({"Plaintext":data,"CiphertextBlob":STANDARD.encode("wrapped")})
            }
            "TrentService.Decrypt" => {
                assert_eq!(request["EncryptionContext"], ctx);
                assert_eq!(request["CiphertextBlob"], STANDARD.encode("rotated"));
                json!({"Plaintext":data})
            }
            "TrentService.ReEncrypt" => {
                assert_eq!(request["SourceEncryptionContext"], ctx);
                assert_eq!(request["DestinationEncryptionContext"], ctx);
                assert_eq!(request["DestinationKeyId"], "alias/next");
                assert_eq!(request["CiphertextBlob"], STANDARD.encode("wrapped"));
                json!({"CiphertextBlob":STANDARD.encode("rotated")})
            }
            _ => panic!("unexpected KMS operation"),
        })
    }

    #[tokio::test]
    async fn migrates_local_values_then_rewraps_only_the_data_key() {
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = Client::from_conf(
            Builder::new()
                .behavior_version_latest()
                .region(Region::new("us-east-1"))
                .credentials_provider(Credentials::new("fixture", "dummy", None, None, "test"))
                .endpoint_url(format!("http://{}", socket.local_addr().unwrap()))
                .build(),
        );
        let server = tokio::spawn(async move {
            axum::serve(socket, Router::new().route("/", post(fake)))
                .await
                .unwrap();
        });
        let keys = Keys::parse(|name| match name {
            "GRAD_SECRETS_KMS_KEY_ID" => Some("alias/current".into()),
            "GRAD_SECRETS_KEYS_OLD" => Some(STANDARD.encode([7; 32])),
            _ => None,
        })
        .unwrap();
        let (ws, name) = ("workspace", "integration:demo");
        let local = encrypt(ws, name, "fixture", &[7; 32]).unwrap();
        let first = reseal(&client, &keys, "alias/current", ws, name, &local)
            .await
            .unwrap();
        assert_eq!(first.key_id, "kms:alias/current");
        assert_ne!(first.ciphertext, local.ciphertext);
        let mut next = reseal(&client, &keys, "alias/next", ws, name, &first)
            .await
            .unwrap();
        assert_eq!(next.key_id, "kms:alias/next");
        assert_eq!(next.nonce, first.nonce);
        assert_eq!(next.ciphertext, first.ciphertext);
        assert_eq!(open(&client, ws, name, &next).await.unwrap(), "fixture");
        next.wrapped_key = None;
        assert!(open(&client, ws, name, &next).await.is_err());
        assert!(reseal(&client, &keys, "alias/next", ws, name, &next)
            .await
            .is_err());
        server.abort();
    }
}
