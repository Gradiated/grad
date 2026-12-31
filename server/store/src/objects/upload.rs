use super::{err, observe, Objects, S3Clients, StoreError};
use aws_credential_types::Credentials;
use aws_sigv4::{
    http_request::{
        sign, PercentEncodingMode, SignableBody, SignableRequest, SignatureLocation,
        SigningSettings, UriPathNormalizationMode,
    },
    sign::v4,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use object_store::signer::Signer;
use std::{
    collections::BTreeMap,
    time::{Duration, SystemTime},
};
use time::OffsetDateTime;

const TTL: Duration = Duration::from_secs(6 * 3600);

pub struct SignedUpload {
    pub url: String,
    pub headers: BTreeMap<&'static str, String>,
    pub expires_at: OffsetDateTime,
}

impl Objects {
    pub async fn signed_put(
        &self,
        key: &str,
        sha256: &str,
        size: u64,
        for_client: bool,
    ) -> Result<Option<SignedUpload>, StoreError> {
        let Self::S3(clients) = self else {
            return Ok(None);
        };
        let path = Self::path(key)?;
        let digest = digest(sha256)?;
        observe("presignUpload", async {
            Ok(clients.sign_put(&path, digest, size, for_client).await?)
        })
        .await
        .map(Some)
    }
}

/// A hex SHA-256 as bytes, checked before any call is observed.
pub(super) fn digest(sha256: &str) -> Result<[u8; 32], StoreError> {
    let mut digest = [0; 32];
    hex::decode_to_slice(sha256, &mut digest).map_err(|_| StoreError::InvalidRecord)?;
    Ok(digest)
}

impl S3Clients {
    /// Not observed: a server-side put signs its own upload.
    pub(super) async fn sign_put(
        &self,
        path: &object_store::path::Path,
        digest: [u8; 32],
        size: u64,
        for_client: bool,
    ) -> Result<SignedUpload, StoreError> {
        let client = if for_client {
            &self.public
        } else {
            &self.internal
        };
        let headers = BTreeMap::from([
            ("content-length", size.to_string()),
            ("x-amz-checksum-sha256", STANDARD.encode(digest)),
        ]);

        // object_store resolves the bucket endpoint and encodes the key but signs
        // only the host. Replace its signature to bind the length and digest too.
        let mut url = client
            .signed_url(http::Method::PUT, path, TTL)
            .await
            .map_err(err)?;
        let requester = url
            .query_pairs()
            .any(|(key, _)| key == "x-amz-request-payer");
        url.set_query(None);
        if requester {
            url.query_pairs_mut()
                .append_pair("x-amz-request-payer", "requester");
        }
        let now = self
            .sign_query(client, "PUT", &mut url, &headers, TTL)
            .await?;
        Ok(SignedUpload {
            url: url.into(),
            headers,
            expires_at: OffsetDateTime::from(now + TTL),
        })
    }

    pub(super) async fn sign_query(
        &self,
        client: &object_store::aws::AmazonS3,
        method: &str,
        url: &mut url::Url,
        headers: &BTreeMap<&str, String>,
        ttl: Duration,
    ) -> Result<SystemTime, StoreError> {
        let credentials = client.credentials().get_credential().await.map_err(err)?;
        let identity = Credentials::new(
            &credentials.key_id,
            &credentials.secret_key,
            credentials.token.clone(),
            None,
            "object_store",
        )
        .into();
        let now = SystemTime::now();
        let mut settings = SigningSettings::default();
        settings.percent_encoding_mode = PercentEncodingMode::Single;
        settings.uri_path_normalization_mode = UriPathNormalizationMode::Disabled;
        settings.signature_location = SignatureLocation::QueryParams;
        settings.expires_in = Some(ttl);
        let params = v4::SigningParams::builder()
            .identity(&identity)
            .region(&self.region)
            .name("s3")
            .time(now)
            .settings(settings)
            .build()
            .map_err(|_| StoreError::Storage)?;
        let request = SignableRequest::new(
            method,
            url.as_str(),
            headers.iter().map(|(key, value)| (*key, value.as_str())),
            SignableBody::UnsignedPayload,
        )
        .map_err(|_| StoreError::Storage)?;
        let instructions = sign(request, &params.into())
            .map_err(|_| StoreError::Storage)?
            .into_parts()
            .0;
        url.query_pairs_mut().extend_pairs(instructions.params());
        Ok(now)
    }
}
