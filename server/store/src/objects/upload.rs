use super::{err, Objects, StoreError};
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
        let client = if for_client {
            &clients.public
        } else {
            &clients.internal
        };
        let mut digest = [0; 32];
        hex::decode_to_slice(sha256, &mut digest).map_err(|_| StoreError::InvalidRecord)?;
        let headers = BTreeMap::from([
            ("content-length", size.to_string()),
            ("x-amz-checksum-sha256", STANDARD.encode(digest)),
        ]);

        // object_store resolves the bucket endpoint and encodes the key but signs
        // only the host. Replace its signature to bind the length and digest too.
        let mut url = client
            .signed_url(http::Method::PUT, &Self::path(key)?, TTL)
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
        settings.expires_in = Some(TTL);
        let params = v4::SigningParams::builder()
            .identity(&identity)
            .region(&clients.region)
            .name("s3")
            .time(now)
            .settings(settings)
            .build()
            .map_err(|_| StoreError::Storage)?;
        let request = SignableRequest::new(
            "PUT",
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
        Ok(Some(SignedUpload {
            url: url.into(),
            headers,
            expires_at: OffsetDateTime::from(now + TTL),
        }))
    }
}
