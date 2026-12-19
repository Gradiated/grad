mod transfers;
mod upload;
pub use upload::SignedUpload;

use crate::{metrics::STORAGE_OPS, Store, StoreError};
use futures_util::{stream::BoxStream, Stream, StreamExt};
use object_store::{
    aws::{AmazonS3, AmazonS3Builder},
    path::Path,
    ObjectMeta, ObjectStore,
};
use std::{
    future::Future,
    path::PathBuf,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Instant,
};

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
    http: reqwest::Client,
}
impl S3Clients {
    fn new(builder: AmazonS3Builder, public_endpoint: Option<String>) -> Result<Self, StoreError> {
        let region = builder
            .get_config_value(&object_store::aws::AmazonS3ConfigKey::Region)
            .unwrap_or_else(|| "us-east-1".to_owned());
        let http = build_http_client(&builder)?;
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
            http,
        })
    }
}

fn build_http_client(builder: &AmazonS3Builder) -> Result<reqwest::Client, StoreError> {
    use object_store::{aws::AmazonS3ConfigKey, ClientConfigKey};
    use std::time::Duration;

    let get = |key| builder.get_config_value(&AmazonS3ConfigKey::Client(key));
    let mut http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .pool_idle_timeout(Duration::from_secs(90));
    if get(ClientConfigKey::AllowInvalidCertificates)
        .map(|v| {
            matches!(
                v.to_ascii_lowercase().as_str(),
                "true" | "1" | "yes" | "y" | "on"
            )
        })
        .unwrap_or(false)
    {
        http = http.danger_accept_invalid_certs(true);
    }
    if let Some(proxy_url) = get(ClientConfigKey::ProxyUrl).filter(|v| !v.is_empty()) {
        let mut proxy = reqwest::Proxy::all(&proxy_url).map_err(|_| StoreError::Configuration)?;
        if let Some(excludes) = get(ClientConfigKey::ProxyExcludes).filter(|v| !v.is_empty()) {
            proxy = proxy.no_proxy(reqwest::NoProxy::from_string(&excludes));
        }
        http = http.proxy(proxy);
    }
    http.build().map_err(|_| StoreError::Configuration)
}
impl Store {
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
                let public = std::env::var("S3_PUBLIC_ENDPOINT").ok();
                self.objects = Some(Objects::s3(builder, public)?);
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

/// A missing object is an answer, not a storage failure, where a key can be
/// missing. A put or a listing gets a 404 only from a missing bucket, so
/// those count, as in the TypeScript server. Nothing here asks the store to
/// refuse an existing key, so "already exists" never arises.
fn unexpected(op: &str, e: &StoreError) -> bool {
    !matches!(e, StoreError::NotFound) || matches!(op, "put" | "listOlder")
}

/// Why an observed call failed. A local file the call reads (`Local`) is not
/// the store, so only `Store` failures count.
enum Failure {
    Store(StoreError),
    Local(StoreError),
}

impl From<StoreError> for Failure {
    fn from(e: StoreError) -> Self {
        Self::Store(e)
    }
}

impl Failure {
    fn local(e: std::io::Error) -> Self {
        Self::Local(e.into())
    }
}

tokio::task_local! {
    /// When the caller gives up on the storage calls it makes.
    static DEADLINE: Instant;
}

/// Runs `work` until `deadline`. A storage call still running then counts as
/// failed: the store was too slow for its caller.
async fn within<T>(
    deadline: Instant,
    work: impl Future<Output = Result<T, StoreError>>,
) -> Result<T, StoreError> {
    let timed = tokio::time::timeout_at(deadline.into(), work);
    DEADLINE
        .scope(deadline, timed)
        .await
        .map_err(|_| StoreError::Unavailable)?
}

/// One object storage call, observed on grad_storage_operation_duration_seconds
/// when dropped and counted on grad_storage_operation_errors_total when it
/// failed.
struct Call {
    op: &'static str,
    start: Instant,
    /// Whether it failed, once it finishes.
    failed: Option<bool>,
    deadline: Option<Instant>,
    /// Failed on a local file before it reached the store: not observed.
    local: bool,
}

impl Call {
    fn start(op: &'static str) -> Self {
        Self {
            op,
            start: Instant::now(),
            failed: None,
            deadline: DEADLINE.try_with(|d| *d).ok(),
            local: false,
        }
    }
    fn failure(op: &'static str) -> Self {
        let mut call = Self::start(op);
        call.failed = Some(true);
        call
    }
}

/// A call dropped unfinished counts only once its caller's deadline passed.
/// A caller that drops it for its own reasons (a client disconnects, a lease
/// is lost) says nothing about the store.
fn counts(failed: Option<bool>, deadline: Option<Instant>, now: Instant) -> bool {
    failed.unwrap_or_else(|| deadline.is_some_and(|d| now >= d))
}

impl Drop for Call {
    fn drop(&mut self) {
        if self.local {
            return;
        }
        crate::metrics::observe_storage(self.op, self.start.elapsed().as_secs_f64());
        if counts(self.failed, self.deadline, Instant::now()) {
            crate::metrics::count_storage_error(self.op);
        }
    }
}

async fn observe<T>(
    op: &'static str,
    call: impl Future<Output = Result<T, Failure>>,
) -> Result<T, StoreError> {
    finish(Call::start(op), call).await
}

async fn finish<T>(
    mut timer: Call,
    call: impl Future<Output = Result<T, Failure>>,
) -> Result<T, StoreError> {
    let result = call.await;
    let failed = matches!(&result, Err(Failure::Store(e)) if unexpected(timer.op, e));
    timer.failed = Some(failed);
    timer.local = matches!(result, Err(Failure::Local(_)));
    result.map_err(|(Failure::Store(e) | Failure::Local(e))| e)
}

/// Every object under some prefixes.
pub(crate) type Listing = BoxStream<'static, Result<ObjectMeta, StoreError>>;

/// One prefix's listing. Each page it waits for, its empty last one too, is one call.
struct Pages {
    op: &'static str,
    entries: BoxStream<'static, object_store::Result<ObjectMeta>>,
    page: Option<Call>,
}

fn pages(
    lists: Vec<BoxStream<'static, object_store::Result<ObjectMeta>>>,
    op: &'static str,
) -> Listing {
    let pages = lists.into_iter().map(move |entries| Pages {
        op,
        entries,
        page: None,
    });
    futures_util::stream::iter(pages).flatten().boxed()
}

impl Stream for Pages {
    type Item = Result<ObjectMeta, StoreError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let poll = this
            .entries
            .poll_next_unpin(cx)
            .map(|entry| entry.map(|e| e.map_err(err)));
        match &poll {
            Poll::Pending => {
                this.page.get_or_insert_with(|| Call::start(this.op));
            }
            // An entry already fetched with its page is no call of its own.
            Poll::Ready(entry) => {
                let failed = matches!(entry, Some(Err(e)) if unexpected(this.op, e));
                match this.page.take() {
                    Some(mut call) => call.failed = Some(failed),
                    None if failed => drop(Call::failure(this.op)),
                    None => (),
                }
            }
        }
        poll
    }
}
/// An object's bytes. The first read error, unless the object is gone, counts
/// once as a failed call. object_store has already retried it by then. The
/// call's duration stays the time to open, as the TypeScript server's did.
struct Body {
    op: &'static str,
    bytes: BoxStream<'static, object_store::Result<bytes::Bytes>>,
    /// Failed or read to the end.
    settled: bool,
    deadline: Option<Instant>,
}

impl Body {
    fn new(
        op: &'static str,
        bytes: BoxStream<'static, object_store::Result<bytes::Bytes>>,
    ) -> Self {
        Self {
            op,
            bytes,
            settled: false,
            deadline: DEADLINE.try_with(|d| *d).ok(),
        }
    }
}

/// Dropped mid-read once its caller's deadline passed, the store was too slow.
impl Drop for Body {
    fn drop(&mut self) {
        if !self.settled && counts(None, self.deadline, Instant::now()) {
            crate::metrics::count_storage_error(self.op);
        }
    }
}

impl Stream for Body {
    type Item = object_store::Result<bytes::Bytes>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let poll = this.bytes.poll_next_unpin(cx);
        match &poll {
            Poll::Ready(Some(Err(e))) if !this.settled => {
                this.settled = true;
                if !matches!(e, object_store::Error::NotFound { .. }) {
                    crate::metrics::count_storage_error(this.op);
                }
            }
            Poll::Ready(None) => this.settled = true,
            _ => (),
        }
        poll
    }
}

impl Objects {
    pub fn local(root: PathBuf) -> Self {
        Self::Local(root)
    }
    /// An S3 bucket; `public_endpoint` signs the links clients follow.
    pub fn s3(
        builder: AmazonS3Builder,
        public_endpoint: Option<String>,
    ) -> Result<Self, StoreError> {
        Ok(Self::S3(Arc::new(S3Clients::new(
            builder,
            public_endpoint,
        )?)))
    }
    /// Only this module calls the bucket, so every call is observed.
    fn client(&self) -> Result<Arc<dyn ObjectStore>, StoreError> {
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
    /// The grad_storage_operation_* ops this backend can call: a directory
    /// has no presigners.
    pub fn ops(&self) -> impl Iterator<Item = &'static str> {
        let s3 = matches!(self, Self::S3(_));
        STORAGE_OPS
            .into_iter()
            .filter(move |op| s3 || !op.starts_with("presign"))
    }
    pub(crate) fn list(&self, prefixes: &[&str]) -> Result<Listing, StoreError> {
        // A storage directory that can't be opened fails the listing it serves.
        let client = self
            .client()
            .inspect_err(|_| drop(Call::failure("listOlder")))?;
        let lists = prefixes
            .iter()
            .map(|prefix| client.list(Some(&Path::from(*prefix))));
        Ok(pages(lists.collect(), "listOlder"))
    }
    /// The upload checksum covers bytes, not whether DuckDB can read them.
    /// Never hold a PostgreSQL connection while downloading or decoding.
    pub(crate) async fn validate_upload(
        &self,
        key: &str,
        digest: &str,
        rows: i64,
        size: u64,
    ) -> Result<(), StoreError> {
        use std::time::Duration;
        static SLOTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(3);
        let permit = tokio::time::timeout(Duration::from_secs(30), SLOTS.acquire())
            .await
            .map_err(|_| StoreError::Unavailable)?
            .map_err(|_| StoreError::Unavailable)?;
        let deadline = Instant::now() + Duration::from_secs(60 + size / 524_288);
        within(deadline, async {
            self.check_import_part(key, size, rows).await?;
            self.decode_upload(key, digest, rows, permit).await
        })
        .await
    }

    async fn decode_upload(
        &self,
        key: &str,
        digest: &str,
        rows: i64,
        permit: tokio::sync::SemaphorePermit<'static>,
    ) -> Result<(), StoreError> {
        use futures_util::TryStreamExt;
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use sha2::{Digest, Sha256};
        use tokio::io::AsyncWriteExt;
        let mut file = tokio::fs::File::from_std(tempfile::tempfile()?);
        let mut hash = Sha256::new();
        let stream = self.stream(key).await?;
        tokio::pin!(stream);
        while let Some(bytes) = stream.try_next().await.map_err(err)? {
            hash.update(&bytes);
            file.write_all(&bytes).await?;
        }
        file.flush().await?;
        if hex::encode(hash.finalize()) != digest {
            return Err(StoreError::InvalidRecord);
        }
        let file = file.into_std().await;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                .map_err(|_| StoreError::InvalidRecord)?;
            let expected = crate::segments::columns(&[], false)?.schema();
            let schema = builder.schema();
            for field in expected.fields() {
                let actual = schema
                    .field_with_name(field.name())
                    .map_err(|_| StoreError::InvalidRecord)?;
                if !field.data_type().equals_datatype(actual.data_type()) {
                    return Err(StoreError::InvalidRecord);
                }
            }
            let reader = builder
                .with_batch_size(256)
                .build()
                .map_err(|_| StoreError::InvalidRecord)?;
            let mut seen = 0i64;
            for batch in reader {
                let batch = batch.map_err(|_| StoreError::InvalidRecord)?;
                for name in ["id", "id_hash", "seq", "kind"] {
                    if batch
                        .column_by_name(name)
                        .is_none_or(|c| c.null_count() != 0)
                    {
                        return Err(StoreError::InvalidRecord);
                    }
                }
                let kinds = batch
                    .column_by_name("kind")
                    .and_then(|c| c.as_any().downcast_ref::<arrow_array::StringArray>())
                    .ok_or(StoreError::InvalidRecord)?;
                if kinds
                    .iter()
                    .any(|k| !matches!(k, Some("record" | "update")))
                {
                    return Err(StoreError::InvalidRecord);
                }
                let seq = batch
                    .column_by_name("seq")
                    .and_then(|c| c.as_any().downcast_ref::<arrow_array::Int64Array>())
                    .ok_or(StoreError::InvalidRecord)?;
                if seq.values().iter().any(|v| !(0..rows).contains(v)) {
                    return Err(StoreError::InvalidRecord);
                }
                for name in ["score_filter", "expected_output", "payload"] {
                    let values = batch
                        .column_by_name(name)
                        .and_then(|c| c.as_any().downcast_ref::<arrow_array::StringArray>())
                        .ok_or(StoreError::InvalidRecord)?;
                    for value in values.iter().flatten() {
                        if name == "payload" && !value.trim_start().starts_with('{') {
                            return Err(StoreError::InvalidRecord);
                        }
                        serde_json::from_str::<serde::de::IgnoredAny>(value)
                            .map_err(|_| StoreError::InvalidRecord)?;
                    }
                }
                let metadata = batch
                    .column_by_name("metadata")
                    .and_then(|c| c.as_any().downcast_ref::<arrow_array::MapArray>())
                    .ok_or(StoreError::InvalidRecord)?;
                let values = metadata
                    .values()
                    .as_any()
                    .downcast_ref::<arrow_array::StringArray>()
                    .ok_or(StoreError::InvalidRecord)?;
                for value in values.iter() {
                    serde_json::from_str::<serde::de::IgnoredAny>(
                        value.ok_or(StoreError::InvalidRecord)?,
                    )
                    .map_err(|_| StoreError::InvalidRecord)?;
                }
                seen += batch.num_rows() as i64;
            }
            if seen != rows {
                return Err(StoreError::InvalidRecord);
            }
            Ok(())
        })
        .await
        .map_err(|_| StoreError::Storage)?
    }

    /// Validate the worker's Parquet envelope before staging, without reading data pages.
    pub(crate) async fn check_import_part(
        &self,
        key: &str,
        size: u64,
        rows: i64,
    ) -> Result<(), StoreError> {
        use parquet::file::metadata::ParquetMetaDataReader;
        let path = Self::path(key)?;
        let start = size.saturating_sub(64 * 1024);
        let tail = self.get_range(&path, start..size).await?;
        if tail.len() < 12 || !tail.ends_with(b"PAR1") {
            return Err(StoreError::InvalidRecord);
        }
        let end = tail.len() - 8;
        let len = u32::from_le_bytes(tail[end..end + 4].try_into().unwrap()) as u64;
        // Never allocate an unbounded range based on a worker-supplied length.
        if len > 8 * 1024 * 1024 || len + 12 > size {
            return Err(StoreError::InvalidRecord);
        }
        let header = if start == 0 {
            tail.slice(..4)
        } else {
            self.get_range(&path, 0..4).await?
        };
        if header.as_ref() != b"PAR1" {
            return Err(StoreError::InvalidRecord);
        }
        let footer = if len <= end as u64 {
            tail.slice(end - len as usize..end)
        } else {
            self.get_range(&path, size - 8 - len..size - 8).await?
        };
        let metadata = ParquetMetaDataReader::decode_metadata(&footer)
            .map_err(|_| StoreError::InvalidRecord)?;
        let schema = metadata.file_metadata().schema_descr();
        if metadata.file_metadata().num_rows() != rows
            || !["id", "id_hash", "payload"]
                .iter()
                .all(|name| schema.columns().iter().any(|c| c.path().string() == *name))
        {
            return Err(StoreError::InvalidRecord);
        }
        Ok(())
    }
    pub async fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        let path = Self::path(key)?;
        observe("get", async {
            let object = self.client()?.get(&path).await.map_err(err)?;
            Ok(object.bytes().await.map_err(err)?.to_vec())
        })
        .await
    }
    pub async fn put(&self, key: &str, data: Vec<u8>) -> Result<(), StoreError> {
        let path = Self::path(key)?;
        observe("put", async {
            self.client()?.put(&path, data.into()).await.map_err(err)?;
            Ok(())
        })
        .await
    }
    pub async fn delete(&self, key: &str) -> Result<(), StoreError> {
        let path = Self::path(key)?;
        observe("delete", async {
            Ok(self.client()?.delete(&path).await.map_err(err)?)
        })
        .await
    }
    pub async fn head(&self, key: &str) -> Result<u64, StoreError> {
        Ok(self.head_meta(key).await?.size)
    }
    pub(crate) async fn head_meta(&self, key: &str) -> Result<ObjectMeta, StoreError> {
        let path = Self::path(key)?;
        observe("head", async {
            Ok(self.client()?.head(&path).await.map_err(err)?)
        })
        .await
    }
}

impl Objects {
    async fn get_range(
        &self,
        path: &Path,
        range: std::ops::Range<u64>,
    ) -> Result<bytes::Bytes, StoreError> {
        observe("getRange", async {
            Ok(self.client()?.get_range(path, range).await.map_err(err)?)
        })
        .await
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
        let path = Self::path(key)?;
        let bytes = observe("getStream", async {
            Ok(self.client()?.get(&path).await.map_err(err)?.into_stream())
        })
        .await?;
        Ok(Body::new("getStream", bytes))
    }
    pub async fn put_file(&self, key: &str, file: &std::path::Path) -> Result<(), StoreError> {
        if matches!(self, Self::S3(_)) {
            let meta = tokio::fs::metadata(file).await?;
            if meta.len() > S3_SINGLE_PUT_MAX_BYTES {
                return Err(StoreError::InvalidRecord);
            }
            let (size, sha256) = hash_file(file).await?;
            return self.put_file_verified(key, file, size, &sha256).await;
        }
        let path = Self::path(key)?;
        observe("put", self.put_file_multipart(path, file)).await
    }

    pub async fn put_file_verified(
        &self,
        key: &str,
        file: &std::path::Path,
        size: u64,
        sha256: &str,
    ) -> Result<(), StoreError> {
        // S3 only stores a FULL_OBJECT SHA-256 checksum on single-part PutObject
        // (up to 5 GiB). Multipart uploads via BufWriter omit SHA-256 or store
        // COMPOSITE, which Cloud's HeadObject checksum verification rejects.
        let path = Self::path(key)?;
        if let Self::S3(clients) = self {
            if size > S3_SINGLE_PUT_MAX_BYTES {
                return Err(StoreError::InvalidRecord);
            }
            let digest = upload::digest(sha256)?;
            let upload = self.put_file_s3_single(clients, path, file, size, digest);
            return observe("put", upload).await;
        }
        observe("put", self.put_file_multipart(path, file)).await
    }

    async fn put_file_multipart(&self, path: Path, file: &std::path::Path) -> Result<(), Failure> {
        use tokio::io::AsyncReadExt;
        let mut reader = tokio::fs::File::open(file).await.map_err(Failure::local)?;
        let mut writer = object_store::buffered::BufWriter::new(self.client()?, path);
        let mut buf = vec![0; 1024 * 1024];
        loop {
            let count = reader.read(&mut buf).await.map_err(Failure::local)?;
            if count == 0 {
                break;
            }
            writer
                .put(bytes::Bytes::copy_from_slice(&buf[..count]))
                .await
                .map_err(err)?;
        }
        // Shutting the writer down completes the upload in the store.
        tokio::io::AsyncWriteExt::shutdown(&mut writer)
            .await
            .map_err(|_| StoreError::Storage)?;
        Ok(())
    }

    async fn put_file_s3_single(
        &self,
        clients: &S3Clients,
        path: Path,
        file: &std::path::Path,
        size: u64,
        digest: [u8; 32],
    ) -> Result<(), Failure> {
        use std::time::Duration;

        let key = path.as_ref();
        let upload = clients.sign_put(&path, digest, size, false).await?;
        // Bound each attempt so a stalled connection cannot hang renew_while indefinitely.
        let attempt_timeout = Duration::from_secs(120 + size / (1024 * 1024));
        const MAX_ATTEMPTS: u32 = 6;

        for attempt in 0..MAX_ATTEMPTS {
            if attempt > 0 {
                let backoff_ms = 200u64
                    .saturating_mul(1u64 << (attempt - 1).min(5))
                    .min(5_000);
                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
            }
            // A retry follows a store failure, which still counts.
            let handle = tokio::fs::File::open(file)
                .await
                .map_err(|e| match attempt {
                    0 => Failure::local(e),
                    _ => StoreError::Storage.into(),
                })?;
            let stream = tokio_util::io::ReaderStream::with_capacity(handle, 64 * 1024);
            let mut req = clients
                .http
                .put(&upload.url)
                .header(http::header::CONTENT_TYPE, "application/octet-stream");
            for (name, value) in &upload.headers {
                req = req.header(*name, value);
            }
            let send = tokio::time::timeout(
                attempt_timeout,
                req.body(reqwest::Body::wrap_stream(stream)).send(),
            )
            .await;
            match send {
                Ok(Ok(resp)) if resp.status().is_success() => return Ok(()),
                Ok(Ok(resp)) => {
                    let status = resp.status();
                    let body = read_error_body(resp).await;
                    // Older S3-compatible backends without flexible checksum support
                    // return 501 Not Implemented; AWS S3 always supports SHA256.
                    if status == reqwest::StatusCode::NOT_IMPLEMENTED {
                        eprintln!(
                            "S3 PUT {key} returned 501 Not Implemented; falling back to multipart upload."
                        );
                        return self.put_file_multipart(path, file).await;
                    }
                    let retryable = status.is_server_error()
                        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
                        || status == reqwest::StatusCode::REQUEST_TIMEOUT
                        || (status == reqwest::StatusCode::BAD_REQUEST
                            && (body.contains("RequestTimeout") || body.contains("SlowDown")));
                    if retryable && attempt + 1 < MAX_ATTEMPTS {
                        continue;
                    }
                    eprintln!("S3 PUT {key} failed ({status}): {body}");
                    return Err(StoreError::Storage.into());
                }
                Ok(Err(error)) => {
                    if attempt + 1 < MAX_ATTEMPTS {
                        continue;
                    }
                    eprintln!("S3 PUT {key} failed: {error}");
                    return Err(StoreError::Storage.into());
                }
                Err(_) => {
                    if attempt + 1 < MAX_ATTEMPTS {
                        continue;
                    }
                    eprintln!(
                        "S3 PUT {key} timed out after {}s",
                        attempt_timeout.as_secs()
                    );
                    return Err(StoreError::Storage.into());
                }
            }
        }
        Err(StoreError::Storage.into())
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
        self.sign(&s.internal, key, seconds).await
    }
    pub async fn public_get(&self, key: &str, seconds: u64) -> Result<Option<String>, StoreError> {
        let Self::S3(s) = self else { return Ok(None) };
        self.sign(&s.public, key, seconds).await
    }
    async fn sign(
        &self,
        client: &AmazonS3,
        key: &str,
        seconds: u64,
    ) -> Result<Option<String>, StoreError> {
        use object_store::signer::Signer;
        let path = Self::path(key)?;
        let ttl = std::time::Duration::from_secs(seconds);
        observe("presignDownload", async {
            let url = client
                .signed_url(http::Method::GET, &path, ttl)
                .await
                .map_err(err)?;
            Ok(Some(url.to_string()))
        })
        .await
    }
}

const S3_SINGLE_PUT_MAX_BYTES: u64 = 5 * 1024 * 1024 * 1024;

async fn read_error_body(mut resp: reqwest::Response) -> String {
    let mut out = Vec::new();
    while let Ok(Some(chunk)) = resp.chunk().await {
        let take = chunk.len().min(4096usize.saturating_sub(out.len()));
        out.extend_from_slice(&chunk[..take]);
        if out.len() >= 4096 {
            break;
        }
    }
    String::from_utf8_lossy(&out).trim().to_owned()
}

async fn hash_file(path: &std::path::Path) -> Result<(u64, String), StoreError> {
    use sha2::{Digest, Sha256};
    use tokio::io::AsyncReadExt;

    let mut file = tokio::fs::File::open(path).await?;
    let mut hash = Sha256::new();
    let mut size = 0u64;
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        size = size.checked_add(n as u64).ok_or(StoreError::Storage)?;
        hash.update(&buf[..n]);
    }
    Ok((size, hex::encode(hash.finalize())))
}

impl Objects {
    pub async fn copy(&self, from: &str, to: &str) -> Result<(), StoreError> {
        let (from, to) = (Self::path(from)?, Self::path(to)?);
        observe("copy", async {
            Ok(self.client()?.copy(&from, &to).await.map_err(err)?)
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn store_failures_and_timed_out_calls_count() {
        use std::time::Duration;
        let count = |op: &str| {
            let ops = crate::metrics::storage_ops();
            let calls = ops.durations.get(op).map_or(0, |h| h.count);
            (calls, ops.errors.get(op).copied().unwrap_or(0))
        };
        // Ops no real call uses, so parallel tests can't move them.
        let _ = observe("test-ok", async { Ok(()) }).await;
        let _ = observe::<()>("test-missing", async { Err(StoreError::NotFound.into()) }).await;
        let gone = std::io::Error::from(std::io::ErrorKind::NotFound);
        let _ = observe::<()>("test-local", async { Err(Failure::local(gone)) }).await;
        let _ = observe::<()>("test-store", async { Err(StoreError::Storage.into()) }).await;
        // A put or a listing gets a 404 only from a missing bucket.
        let missing = StoreError::NotFound;
        assert!(unexpected("put", &missing) && unexpected("listOlder", &missing));
        assert!(!unexpected("head", &missing) && !unexpected("copy", &missing));
        // A caller that gives up for its own reasons says nothing about the store.
        let cancelled = observe::<()>("test-cancelled", std::future::pending());
        assert!(tokio::time::timeout(Duration::from_millis(10), cancelled)
            .await
            .is_err());
        // A call still running at its caller's deadline was too slow.
        let deadline = Instant::now() + Duration::from_millis(10);
        let slow = observe::<()>("test-deadline", std::future::pending());
        let timed_out = within(deadline, slow);
        assert!(matches!(timed_out.await, Err(StoreError::Unavailable)));
        let reading = within(deadline + Duration::from_millis(10), async {
            Ok(Body::new(
                "test-reading",
                futures_util::stream::pending().boxed(),
            ))
        });
        let body = reading.await.unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
        drop(body);
        assert_eq!(count("test-ok"), (1, 0));
        assert_eq!(count("test-missing"), (1, 0));
        assert_eq!(count("test-local"), (0, 0));
        assert_eq!(count("test-store"), (1, 1));
        assert_eq!(count("test-cancelled"), (1, 0));
        assert_eq!(count("test-deadline"), (1, 1));
        assert_eq!(count("test-reading"), (0, 1));
        let now = Instant::now();
        let (past, later) = (now - Duration::from_secs(1), now + Duration::from_secs(1));
        assert!(!counts(None, None, now) && !counts(None, Some(later), now));
        assert!(counts(None, Some(past), now) && counts(Some(true), None, now));
        assert!(!counts(Some(false), Some(past), now));

        // A source file that is gone is not a storage failure.
        let dir = tempfile::tempdir().unwrap();
        let objects = Objects::local(dir.path().into());
        // A source file that is gone is not a storage failure.
        let missing = dir.path().join("missing");
        let path = Objects::path("ws/a/b").unwrap();
        let upload = objects.put_file_multipart(path, &missing).await;
        assert!(matches!(upload, Err(Failure::Local(_))));

        // Each prefix's listing is its own call, even an empty one.
        let empty = || {
            futures_util::stream::once(tokio::task::yield_now())
                .filter_map(|()| async { None })
                .boxed()
        };
        let listing = pages(vec![empty(), empty(), empty()], "test-list");
        assert_eq!(listing.collect::<Vec<_>>().await.len(), 0);
        assert_eq!(count("test-list"), (3, 0));

        // A read error counts once; the call's duration was observed on open.
        let broken = Body::new(
            "test-body",
            futures_util::stream::iter((0..3).map(|i| match i {
                0 => Ok(bytes::Bytes::from_static(b"x")),
                _ => Err(object_store::Error::NotImplemented),
            }))
            .boxed(),
        );
        assert_eq!(broken.collect::<Vec<_>>().await.len(), 3);
        assert_eq!(count("test-body"), (0, 1));
        let gone = object_store::Error::NotFound {
            path: "ws/a/b".into(),
            source: "deleted".into(),
        };
        let deleted = Body::new(
            "test-deleted",
            futures_util::stream::iter([Err(gone)]).boxed(),
        );
        assert_eq!(deleted.collect::<Vec<_>>().await.len(), 1);
        assert_eq!(count("test-deleted"), (0, 0));
    }

    #[tokio::test]
    async fn a_storage_directory_that_cannot_open_fails_every_op() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let objects = Objects::local(file.path().into());
        assert_eq!(objects.ops().count(), 8);
        // Other tests call these ops too, so only a rise is certain.
        let errors = |op| crate::metrics::storage_ops().errors.get(op).copied();
        let (list, range) = (errors("listOlder"), errors("getRange"));
        assert!(objects.list(&["ws"]).is_err());
        assert!(objects.check_import_part("ws/a/b", 100, 1).await.is_err());
        assert!(errors("listOlder") > list && errors("getRange") > range);
    }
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
        assert_eq!(objects.ops().collect::<Vec<_>>(), STORAGE_OPS);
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

    #[tokio::test]
    async fn put_file_sends_single_part_sha256_put_to_s3() {
        use base64::{engine::general_purpose::STANDARD, Engine};
        use sha2::{Digest, Sha256};
        use std::io::Write;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut payload = vec![0u8; 128 * 1024 + 37];
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }
        let expected_sha_b64 = STANDARD.encode(Sha256::digest(&payload));

        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&payload).unwrap();
        file.flush().unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 8192];
            let header_end = loop {
                let n = socket.read(&mut buf).await.unwrap();
                assert!(n > 0, "unexpected EOF reading headers");
                raw.extend_from_slice(&buf[..n]);
                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let head = String::from_utf8(raw[..header_end].to_vec()).unwrap();
            let content_length: usize = head
                .lines()
                .skip(1)
                .find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse().unwrap())
                })
                .expect("missing content-length header");
            let mut body = raw[header_end..].to_vec();
            while body.len() < content_length {
                let n = socket.read(&mut buf).await.unwrap();
                assert!(n > 0, "unexpected EOF reading body");
                body.extend_from_slice(&buf[..n]);
            }
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            (head, body)
        });

        let builder = AmazonS3Builder::new()
            .with_access_key_id("fixture")
            .with_secret_access_key("fixture")
            .with_region("us-east-1")
            .with_bucket_name("grad")
            .with_allow_http(true)
            .with_endpoint(format!("http://{addr}"));
        let objects = Objects::S3(Arc::new(S3Clients::new(builder, None).unwrap()));
        objects
            .put_file("artifacts/ws_1/deadbeef", file.path())
            .await
            .unwrap();

        let (head, body) = server.await.unwrap();
        let request_line = head.lines().next().unwrap();
        assert!(
            request_line.starts_with("PUT /grad/artifacts/ws_1/deadbeef?"),
            "unexpected request line: {request_line}"
        );
        assert!(
            !request_line.contains("uploads") && !request_line.contains("partNumber"),
            "put_file must not use multipart upload: {request_line}"
        );
        let headers: std::collections::BTreeMap<String, String> = head
            .lines()
            .skip(1)
            .filter_map(|line| {
                let (k, v) = line.split_once(':')?;
                Some((k.trim().to_ascii_lowercase(), v.trim().to_owned()))
            })
            .collect();
        assert_eq!(headers["content-length"], payload.len().to_string());
        assert_eq!(headers["x-amz-checksum-sha256"], expected_sha_b64);
        assert_eq!(headers["content-type"], "application/octet-stream");
        assert!(!headers.contains_key("transfer-encoding"));
        assert_eq!(body, payload);
    }
}
