mod upload;
pub use upload::SignedUpload;

use crate::{Store, StoreError};
use object_store::{
    aws::{AmazonS3, AmazonS3Builder},
    path::Path,
    ObjectStore,
};
use std::{path::PathBuf, sync::Arc};

#[derive(Clone)]
pub enum Objects {
    Local(PathBuf),
    S3(Arc<S3Clients>),
}

/// Sign URLs against their destination. Rewriting the hostname after signing
/// invalidates SigV4, even when both origins point to the same storage.
pub struct S3Clients {
    region: String,
    internal: Arc<AmazonS3>,
    public: Arc<AmazonS3>,
}
impl S3Clients {
    fn new(builder: AmazonS3Builder, public_endpoint: Option<String>) -> Result<Self, StoreError> {
        let region = builder
            .get_config_value(&object_store::aws::AmazonS3ConfigKey::Region)
            .unwrap_or_else(|| "us-east-1".to_owned());
        let internal = Arc::new(
            builder
                .clone()
                .build()
                .map_err(|_| StoreError::Configuration)?,
        );
        let public = match public_endpoint.filter(|v| !v.is_empty()) {
            Some(endpoint) => Arc::new(
                builder
                    .with_allow_http(endpoint.starts_with("http://"))
                    .with_endpoint(endpoint)
                    .build()
                    .map_err(|_| StoreError::Configuration)?,
            ),
            None => internal.clone(),
        };
        Ok(Self {
            region,
            internal,
            public,
        })
    }
}
impl Store {
    pub async fn local_transfer_key(&self) -> Result<[u8; 32], StoreError> {
        self.client()
            .await?
            .query_one(
                "SELECT material FROM grad_local_transfer_key WHERE singleton",
                &[],
            )
            .await?
            .try_get::<_, &[u8]>(0)?
            .try_into()
            .map_err(|_| StoreError::Configuration)
    }

    pub fn objects(&self) -> Result<&Objects, StoreError> {
        self.objects.as_ref().ok_or(StoreError::Storage)
    }
    pub fn with_object_env(mut self) -> Result<Self, StoreError> {
        if let Ok(bucket) = std::env::var("S3_BUCKET") {
            if !bucket.trim().is_empty() {
                let mut builder = AmazonS3Builder::from_env().with_bucket_name(bucket);
                if let Ok(region) = std::env::var("S3_REGION") {
                    builder = builder.with_region(region);
                }
                if let Ok(endpoint) = std::env::var("S3_ENDPOINT") {
                    builder = builder
                        .with_allow_http(endpoint.starts_with("http://"))
                        .with_endpoint(endpoint);
                }
                let clients = S3Clients::new(builder, std::env::var("S3_PUBLIC_ENDPOINT").ok())?;
                self.objects = Some(Objects::S3(Arc::new(clients)));
            }
        }
        Ok(self)
    }
}
fn err(e: object_store::Error) -> StoreError {
    match e {
        object_store::Error::NotFound { .. } => StoreError::NotFound,
        _ => StoreError::Storage,
    }
}
impl Objects {
    pub fn local(root: PathBuf) -> Self {
        Self::Local(root)
    }
    pub(crate) fn client(&self) -> Result<Arc<dyn ObjectStore>, StoreError> {
        match self {
            Self::S3(s) => Ok(s.internal.clone()),
            Self::Local(dir) => {
                std::fs::create_dir_all(dir)?;
                Ok(Arc::new(
                    object_store::local::LocalFileSystem::new_with_prefix(dir).map_err(err)?,
                ))
            }
        }
    }
    pub(crate) fn path(key: &str) -> Result<Path, StoreError> {
        if key.is_empty() || key.starts_with('/') || key.contains('\\') {
            return Err(StoreError::InvalidRecord);
        }
        Path::parse(key).map_err(|_| StoreError::InvalidRecord)
    }
    pub async fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        Ok(self
            .client()?
            .get(&Self::path(key)?)
            .await
            .map_err(err)?
            .bytes()
            .await
            .map_err(err)?
            .to_vec())
    }
    pub async fn put(&self, key: &str, data: Vec<u8>) -> Result<(), StoreError> {
        self.client()?
            .put(&Self::path(key)?, data.into())
            .await
            .map_err(err)?;
        Ok(())
    }
    pub async fn delete(&self, key: &str) -> Result<(), StoreError> {
        self.client()?.delete(&Self::path(key)?).await.map_err(err)
    }
    pub async fn head(&self, key: &str) -> Result<u64, StoreError> {
        Ok(self
            .client()?
            .head(&Self::path(key)?)
            .await
            .map_err(err)?
            .size)
    }
}

/// Keep object names compatible with the original encodeURIComponent layout.
pub fn workspace_key(ws: &str) -> String {
    use percent_encoding::{utf8_percent_encode, NON_ALPHANUMERIC};
    const ALLOWED: percent_encoding::AsciiSet = NON_ALPHANUMERIC
        .remove(b'-')
        .remove(b'.')
        .remove(b'_')
        .remove(b'~')
        .remove(b'!')
        .remove(b'*')
        .remove(b'\'')
        .remove(b'(')
        .remove(b')');
    utf8_percent_encode(ws, &ALLOWED).to_string()
}

impl Objects {
    pub async fn stream(
        &self,
        key: &str,
    ) -> Result<
        impl futures_util::Stream<Item = Result<bytes::Bytes, object_store::Error>> + Send + 'static,
        StoreError,
    > {
        Ok(self
            .client()?
            .get(&Self::path(key)?)
            .await
            .map_err(err)?
            .into_stream())
    }
    pub async fn put_file(&self, key: &str, file: &std::path::Path) -> Result<(), StoreError> {
        use tokio::io::AsyncReadExt;
        let mut reader = tokio::fs::File::open(file).await?;
        let mut writer = object_store::buffered::BufWriter::new(self.client()?, Self::path(key)?);
        let mut buf = vec![0; 1024 * 1024];
        loop {
            let count = reader.read(&mut buf).await?;
            if count == 0 {
                break;
            }
            writer
                .put(bytes::Bytes::copy_from_slice(&buf[..count]))
                .await
                .map_err(err)?;
        }
        tokio::io::AsyncWriteExt::shutdown(&mut writer).await?;
        Ok(())
    }
    pub async fn signed_get(&self, key: &str) -> Result<Option<String>, StoreError> {
        self.signed_get_for(key, 3600).await
    }
    pub async fn signed_get_for(
        &self,
        key: &str,
        seconds: u64,
    ) -> Result<Option<String>, StoreError> {
        let Self::S3(s) = self else { return Ok(None) };
        Self::sign(&s.internal, key, seconds).await
    }
    pub async fn public_get(&self, key: &str, seconds: u64) -> Result<Option<String>, StoreError> {
        let Self::S3(s) = self else { return Ok(None) };
        Self::sign(&s.public, key, seconds).await
    }
    async fn sign(
        client: &AmazonS3,
        key: &str,
        seconds: u64,
    ) -> Result<Option<String>, StoreError> {
        use object_store::signer::Signer;
        let url = client
            .signed_url(
                http::Method::GET,
                &Self::path(key)?,
                std::time::Duration::from_secs(seconds),
            )
            .await
            .map_err(err)?;
        Ok(Some(url.to_string()))
    }
}

impl Objects {
    pub async fn copy(&self, from: &str, to: &str) -> Result<(), StoreError> {
        self.client()?
            .copy(&Self::path(from)?, &Self::path(to)?)
            .await
            .map_err(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn presigned_links_use_the_callers_endpoint() {
        let b = AmazonS3Builder::new()
            .with_access_key_id("fixture")
            .with_secret_access_key("fixture")
            .with_region("us-east-1")
            .with_bucket_name("grad")
            .with_allow_http(true)
            .with_endpoint("http://internal.test:8333");
        let clients = S3Clients::new(b, Some("http://127.0.0.1:18786".into())).unwrap();
        let objects = Objects::S3(Arc::new(clients));
        let key = "ws/team/data.parquet";
        let worker = objects.signed_get(key).await.unwrap().unwrap();
        let user = objects.public_get(key, 900).await.unwrap().unwrap();
        assert!(worker.starts_with("http://internal.test:8333/grad/ws/team/data.parquet?"));
        assert!(user.starts_with("http://127.0.0.1:18786/grad/ws/team/data.parquet?"));
        assert!(worker.contains("X-Amz-Signature="));
        assert!(user.contains("X-Amz-Expires=900"));
    }

    #[tokio::test]
    async fn presigned_uploads_bind_both_headers_and_scope_to_the_correct_endpoint() {
        let builder = AmazonS3Builder::new()
            .with_access_key_id("fixture")
            .with_secret_access_key("fixture")
            .with_token("temporary")
            .with_region("eu-central-1")
            .with_bucket_name("grad")
            .with_allow_http(true)
            .with_endpoint("http://internal.test:8333");
        let clients = S3Clients::new(builder, Some("https://external.test".into())).unwrap();
        let objects = Objects::S3(Arc::new(clients));
        let digest = "00".repeat(32);
        for (public, host, prefix) in [
            (true, "https://external.test", "uploads/team%2Fproject"),
            (
                false,
                "http://internal.test:8333",
                "ws/team%2Fproject/jobs/run_1/1",
            ),
        ] {
            let key = format!("{prefix}/{digest}");
            let upload = objects
                .signed_put(&key, &digest, 17, public)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(upload.headers["content-length"], "17");
            assert_eq!(
                upload.headers["x-amz-checksum-sha256"],
                "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
            );
            let url = url::Url::parse(&upload.url).unwrap();
            assert_eq!(url.origin().ascii_serialization(), host);
            assert_eq!(url.path(), format!("/grad/{}", key.replace('%', "%25")));
            let query = url
                .query_pairs()
                .collect::<std::collections::BTreeMap<_, _>>();
            assert_eq!(
                query["X-Amz-SignedHeaders"],
                "content-length;host;x-amz-checksum-sha256"
            );
            assert_eq!(query["X-Amz-Expires"], "21600");
            assert_eq!(query["X-Amz-Security-Token"], "temporary");
            assert!(query["X-Amz-Credential"].ends_with("/eu-central-1/s3/aws4_request"));
            assert_eq!(query["X-Amz-Signature"].len(), 64);
        }
    }
}
