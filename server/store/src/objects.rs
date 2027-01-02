/// Writes a line to stderr, ignoring a failed write: a log can't fail the
/// call it describes, as `eprintln!`, which panics then, could.
macro_rules! report {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr().lock(), $($arg)*);
    }};
}

mod transfers;
mod upload;
mod versions;
pub use upload::SignedUpload;
pub(crate) use versions::PurgeOutcome;

use crate::{
    metrics::{LIST_OLDER, PUT, STORAGE_OPS},
    Store, StoreError,
};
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
    pub(crate) bucket: String,
    region: String,
    internal: Arc<AmazonS3>,
    public: Arc<AmazonS3>,
    http: reqwest::Client,
}
impl S3Clients {
    fn new(builder: AmazonS3Builder, public_endpoint: Option<String>) -> Result<Self, StoreError> {
        let bucket = builder
            .get_config_value(&object_store::aws::AmazonS3ConfigKey::Bucket)
            .ok_or(StoreError::Configuration)?;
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
            bucket,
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
                self.queue_version_purge =
                    std::env::var("GRAD_QUEUE_VERSION_PURGE").as_deref() == Ok("true");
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
    !matches!(e, StoreError::NotFound) || op == PUT || op == LIST_OLDER
}

/// Separate storage failures from errors reading a local input file.
enum Failure {
    Store(StoreError),
    Local(StoreError),
    /// A missing bucket or unconfirmed S3 delete counts as a storage error.
    /// Callers still see NotFound.
    UnexpectedNotFound,
    /// The store couldn't be opened (a storage directory), so no request
    /// was made: it counts, without a duration sample.
    Unopened(StoreError),
    /// Failed on a local file after the call had already reached the store:
    /// timed, but not counted as the store's failure.
    Reached(StoreError),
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
    fn into_error(self) -> StoreError {
        match self {
            Self::Store(e) | Self::Local(e) | Self::Unopened(e) | Self::Reached(e) => e,
            Self::UnexpectedNotFound => StoreError::NotFound,
        }
    }
}

enum Missing {
    Bucket,
    Key,
}

/// Gateways can append parenthesized notes with arrows and links. Never
/// discard a second XML error just because it appears in parentheses.
fn without_gateway_notes(body: &str) -> &str {
    let mut xml = body;
    let mut depth = 0;
    for (i, ch) in body.rmatch_indices(['(', ')']) {
        if !xml.ends_with(')') {
            break;
        }
        depth += if ch == ")" { 1 } else { -1 };
        if depth == 0 {
            xml = body[..i].trim_end();
        }
    }

    let notes = &body[xml.len()..];
    if notes
        .split('<')
        .skip(1)
        .all(|s| s.starts_with("https://") || s.starts_with("http://"))
    {
        xml
    } else {
        body
    }
}

/// object_store exposes transport errors, but the response type carrying
/// the S3 404 body is private. Parse the XML with DTDs disabled.
fn s3_missing(message: &str) -> Option<Missing> {
    let (_, body) = message.split_once("404 Not Found: ")?;
    let xml = without_gateway_notes(body.trim());
    let Ok(doc) = roxmltree::Document::parse(xml) else {
        // Preserve the bucket alarm on malformed responses. A text match
        // must never confirm that an object is gone.
        return body
            .contains("<Code>NoSuchBucket</Code>")
            .then_some(Missing::Bucket);
    };
    let root = doc.root_element();
    let mut codes = 0;
    let mut missing_key = false;

    for code in doc.descendants().filter(|n| n.has_tag_name("Code")) {
        if code.ancestors().any(|n| n.has_tag_name("Message")) {
            continue;
        }
        codes += 1;
        if code.children().any(|n| n.is_element()) {
            continue;
        }

        // Comments and processing instructions can split a single code.
        let text: String = code
            .children()
            .filter(|n| n.is_text())
            .filter_map(|n| n.text())
            .collect();
        match text.trim() {
            "NoSuchBucket" => return Some(Missing::Bucket),
            "NoSuchKey" => missing_key = code.parent() == Some(root),
            _ => {}
        }
    }

    // Only one direct Code can confirm deletion. Retry conflicting reports,
    // a second document or incomplete markup following the first.
    (root.has_tag_name("Error") && codes == 1 && missing_key).then_some(Missing::Key)
}

/// The store's error in an observed call.
fn failure(e: object_store::Error) -> Failure {
    if let object_store::Error::NotFound { source, .. } = &e {
        if matches!(s3_missing(&source.to_string()), Some(Missing::Bucket)) {
            return Failure::UnexpectedNotFound;
        }
    }
    Failure::Store(err(e))
}

/// Only encrypted history reads opt into retryable transport errors.
fn history_failure(error: object_store::Error) -> Failure {
    use object_store::client::{HttpError, HttpErrorKind};
    use std::error::Error;

    let mut cause = error.source();
    while let Some(e) = cause {
        // Only classify transport failures here. S3 status responses
        // retain the normal storage error mapping.
        if let Some(http) = e.downcast_ref::<HttpError>() {
            if matches!(
                http.kind(),
                HttpErrorKind::Connect
                    | HttpErrorKind::Request
                    | HttpErrorKind::Timeout
                    | HttpErrorKind::Interrupted
            ) {
                return Failure::Store(StoreError::Unavailable);
            }
            break;
        }
        // Before headers the retry wrapper can expose reqwest directly.
        // A peer closing an established connection is a request error.
        if let Some(http) = e.downcast_ref::<reqwest::Error>() {
            if http.is_request() || http.is_timeout() || http.is_connect() {
                return Failure::Store(StoreError::Unavailable);
            }
            break;
        }
        cause = e.source();
    }
    failure(error)
}

/// One object storage call. Once it finishes, it's observed on
/// grad_storage_operation_duration_seconds and, if the store failed it,
/// counted on grad_storage_operation_errors_total. A call dropped before it
/// finishes (its caller timed out, disconnected or lost a lease) has no
/// outcome: it counts on grad_storage_operations_cancelled_total instead,
/// with no duration, as Postgres queries do.
struct Call {
    op: &'static str,
    start: Instant,
    finished: bool,
    failed: bool,
    /// Failed on a local file, not the store: not observed.
    local: bool,
}

impl Call {
    fn start(op: &'static str) -> Self {
        Self {
            op,
            start: Instant::now(),
            finished: false,
            failed: false,
            local: false,
        }
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        if !self.finished {
            crate::metrics::cancel_storage(self.op);
        } else if !self.local {
            let seconds = self.start.elapsed().as_secs_f64();
            crate::metrics::observe_storage(self.op, seconds, self.failed);
        }
    }
}

tokio::task_local! {
    /// Time the call in progress spent on its own diagnostics.
    static ASIDE: std::cell::Cell<std::time::Duration>;
}

/// Leaves `work`'s time out of the duration of the call it runs in.
async fn aside<T>(work: impl Future<Output = T>) -> T {
    let began = Instant::now();
    let out = work.await;
    let _ = ASIDE.try_with(|aside| aside.set(aside.get() + began.elapsed()));
    out
}

async fn observe<T>(
    op: &'static str,
    call: impl Future<Output = Result<T, Failure>>,
) -> Result<T, StoreError> {
    let mut timer = Call::start(op);
    let timed = async {
        let result = call.await;
        (result, ASIDE.with(std::cell::Cell::get))
    };
    let (result, aside) = ASIDE.scope(Default::default(), timed).await;
    timer.start += aside;
    timer.finished = true;
    match &result {
        Ok(_) => (),
        Err(Failure::Store(e)) => timer.failed = unexpected(op, e),
        Err(Failure::UnexpectedNotFound) => timer.failed = true,
        Err(Failure::Local(_)) => timer.local = true,
        Err(Failure::Unopened(_)) => {
            timer.local = true;
            crate::metrics::count_storage_error(op);
        }
        Err(Failure::Reached(_)) => (),
    }
    result.map_err(Failure::into_error)
}

/// Every object under some prefixes.
pub(crate) type Listing = BoxStream<'static, Result<ObjectMeta, StoreError>>;

/// One prefix's listing. On S3, each page it waits for, its empty last one
/// too, is one call: one request. A storage directory makes no requests, so
/// its whole walk of the prefix is one call, timed by the time spent waiting
/// on it (the sweep's pauses between ticks aren't). A call dropped before it
/// finishes is cancelled: on S3 a page request in flight, so a listing
/// dropped between pages cancels nothing, and on a storage directory its
/// walk.
struct Pages {
    op: &'static str,
    entries: BoxStream<'static, object_store::Result<ObjectMeta>>,
    page: Option<Call>,
    /// For a directory: the walk's wait so far, and when the current wait began.
    walk: Option<(std::time::Duration, Option<Instant>)>,
    ended: bool,
}

fn pages(
    lists: Vec<BoxStream<'static, object_store::Result<ObjectMeta>>>,
    op: &'static str,
    walk: bool,
) -> Listing {
    let pages = lists.into_iter().map(move |entries| Pages {
        op,
        entries,
        page: None,
        walk: walk.then_some((std::time::Duration::ZERO, None)),
        ended: false,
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
            .map(|entry| entry.map(|e| e.map_err(failure)));
        let failed = match &poll {
            Poll::Ready(Some(Err(Failure::UnexpectedNotFound))) => true,
            Poll::Ready(Some(Err(Failure::Store(e)))) => unexpected(this.op, e),
            _ => false,
        };
        let ends = failed || matches!(poll, Poll::Ready(None));
        if let Some((waited, since)) = &mut this.walk {
            match &poll {
                Poll::Pending => {
                    since.get_or_insert_with(Instant::now);
                }
                Poll::Ready(_) => {
                    if let Some(since) = since.take() {
                        *waited += since.elapsed();
                    }
                    if ends && !this.ended {
                        this.ended = true;
                        let seconds = waited.as_secs_f64();
                        crate::metrics::observe_storage(this.op, seconds, failed);
                    }
                }
            }
        } else {
            match &poll {
                Poll::Pending => {
                    this.page.get_or_insert_with(|| Call::start(this.op));
                }
                // An entry already fetched with its page is no call of its own.
                Poll::Ready(_) => match this.page.take() {
                    Some(mut call) => (call.finished, call.failed) = (true, failed),
                    // Failed without a request to time: count it, with no duration.
                    None if failed => crate::metrics::count_storage_error(this.op),
                    None => (),
                },
            }
            this.ended |= ends;
        }
        poll.map(|entry| entry.map(|e| e.map_err(Failure::into_error)))
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // A page's own call counts itself cancelled when dropped.
        if self.walk.is_some() && !self.ended {
            crate::metrics::cancel_storage(self.op);
        }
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
    /// The store, for an observed call.
    fn open(&self) -> Result<Arc<dyn ObjectStore>, Failure> {
        self.client().map_err(|error| match error {
            StoreError::NotFound => Failure::Store(error),
            _ => Failure::Unopened(error),
        })
    }

    async fn open_for_put(&self) -> Result<Arc<dyn ObjectStore>, Failure> {
        if let Self::Local(dir) = self {
            tokio::fs::create_dir_all(dir)
                .await
                .map_err(|e| Failure::Unopened(e.into()))?;
        }
        self.open()
    }

    /// Only this module calls the bucket, so every call is observed.
    fn client(&self) -> Result<Arc<dyn ObjectStore>, StoreError> {
        match self {
            Self::S3(s) => Ok(s.internal.clone()),
            Self::Local(dir) => {
                match std::fs::metadata(dir) {
                    Ok(meta) if meta.is_dir() => (),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Err(StoreError::NotFound)
                    }
                    _ => return Err(StoreError::Storage),
                }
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
        let client = match self.client() {
            Ok(client) => client,
            Err(StoreError::NotFound) => return Ok(Box::pin(futures_util::stream::empty())),
            Err(error) => {
                crate::metrics::count_storage_error(LIST_OLDER);
                return Err(error);
            }
        };
        let lists = prefixes
            .iter()
            .map(|prefix| client.list(Some(&Path::from(*prefix))));
        Ok(pages(
            lists.collect(),
            LIST_OLDER,
            matches!(self, Self::Local(_)),
        ))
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
        tokio::time::timeout(Duration::from_secs(60 + size / 524_288), async {
            self.check_import_part(key, size, rows).await?;
            self.decode_upload(key, digest, rows, permit).await
        })
        .await
        .map_err(|_| StoreError::Unavailable)?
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
        self.get_with(key, failure).await
    }

    pub(crate) async fn get_for_history(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        self.get_with(key, history_failure).await
    }

    async fn get_with(
        &self,
        key: &str,
        classify: fn(object_store::Error) -> Failure,
    ) -> Result<Vec<u8>, StoreError> {
        let path = Self::path(key)?;
        observe("get", async {
            let object = self.open()?.get(&path).await.map_err(classify)?;
            Ok(object.bytes().await.map_err(classify)?.to_vec())
        })
        .await
    }
    pub async fn put(&self, key: &str, data: Vec<u8>) -> Result<(), StoreError> {
        let path = Self::path(key)?;
        observe(PUT, async {
            self.open_for_put()
                .await?
                .put(&path, data.into())
                .await
                .map_err(failure)?;
            Ok(())
        })
        .await
    }
    pub async fn delete(&self, key: &str) -> Result<(), StoreError> {
        let path = Self::path(key)?;
        observe("delete", async {
            match self.open()?.delete(&path).await {
                // Some compatible stores report a missing key instead of 204.
                Err(object_store::Error::NotFound { source, .. })
                    if matches!(self, Self::S3(_)) =>
                {
                    match s3_missing(&source.to_string()) {
                        Some(Missing::Key) => Ok(()),
                        Some(Missing::Bucket) | None => Err(Failure::UnexpectedNotFound),
                    }
                }
                result => result.map_err(failure),
            }
        })
        .await
    }
    pub async fn head(&self, key: &str) -> Result<u64, StoreError> {
        Ok(self.head_meta(key).await?.size)
    }
    pub(crate) async fn head_meta(&self, key: &str) -> Result<ObjectMeta, StoreError> {
        let path = Self::path(key)?;
        observe("head", async {
            self.open()?.head(&path).await.map_err(failure)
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
            self.open()?.get_range(path, range).await.map_err(failure)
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
        // Timed until the object opens, as in the TypeScript server: how the
        // read after it ends isn't counted.
        observe("getStream", async {
            let object = self.open()?.get(&path).await.map_err(failure)?;
            Ok(object.into_stream())
        })
        .await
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
        observe(PUT, self.put_file_multipart(path, file)).await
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
            return observe(PUT, upload).await;
        }
        observe(PUT, self.put_file_multipart(path, file)).await
    }

    /// A store error, on a part or at shutdown, is the store's failure, a
    /// missing bucket's too, and its caller gets Storage, as from the
    /// presigned PUT: publishing a training artifact fails its run on that.
    async fn put_file_multipart(&self, path: Path, file: &std::path::Path) -> Result<(), Failure> {
        use tokio::io::AsyncReadExt;
        let mut reader = tokio::fs::File::open(file).await.map_err(Failure::local)?;
        let store = self.open_for_put().await?;
        let mut writer =
            object_store::buffered::BufWriter::with_capacity(store, path, MULTIPART_AFTER);
        let mut buf = vec![0; 1024 * 1024];
        let mut written = 0;
        loop {
            let read = reader.read(&mut buf).await;
            let count = read.map_err(|e| read_failed(written, e))?;
            if count == 0 {
                break;
            }
            written += count;
            writer
                .put(bytes::Bytes::copy_from_slice(&buf[..count]))
                .await
                .map_err(|_| StoreError::Storage)?;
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

        // Whether any attempt failed on the store. If one did, the upload
        // counts as the store's failure however its last attempt ended.
        let mut store_failed = false;
        // Whether a request went out, so a local failure is still timed.
        let mut reached = false;
        let blame = |local: bool, store_failed: bool, reached: bool| match (
            local && !store_failed,
            reached,
        ) {
            (false, _) => StoreError::Storage.into(),
            (true, true) => Failure::Reached(StoreError::Storage),
            (true, false) => Failure::Local(StoreError::Storage),
        };
        for attempt in 0..MAX_ATTEMPTS {
            if attempt > 0 {
                let backoff_ms = 200u64
                    .saturating_mul(1u64 << (attempt - 1).min(5))
                    .min(5_000);
                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
            }
            let handle = tokio::fs::File::open(file)
                .await
                .map_err(|_| blame(true, store_failed, reached))?;
            let read = tokio_util::io::ReaderStream::with_capacity(handle, 64 * 1024);
            let body = Source::new(read, size);
            let source = body.state();
            let mut req = clients
                .http
                .put(&upload.url)
                .header(http::header::CONTENT_TYPE, "application/octet-stream");
            for (name, value) in &upload.headers {
                req = req.header(*name, value);
            }
            let began = Instant::now();
            let send = tokio::time::timeout(
                attempt_timeout,
                req.body(reqwest::Body::wrap_stream(body)).send(),
            )
            .await;
            reached = true;
            let last = attempt + 1 == MAX_ATTEMPTS;
            match send {
                Ok(Ok(resp)) if resp.status().is_success() => return Ok(()),
                Ok(Ok(resp)) => {
                    let Refusal {
                        status,
                        at: answered,
                        seen,
                        body,
                    } = refusal(resp, &source).await;
                    // Older S3-compatible backends without flexible checksum support
                    // return 501 Not Implemented; AWS S3 always supports SHA256.
                    if status == reqwest::StatusCode::NOT_IMPLEMENTED {
                        report!(
                            "S3 PUT {key} returned 501 Not Implemented; falling back to multipart upload."
                        );
                        let fallback = self.put_file_multipart(path, file).await;
                        return fallback.map_err(|failure| match failure {
                            Failure::Local(e) | Failure::Reached(e) if store_failed => {
                                Failure::Store(e)
                            }
                            Failure::Local(e) => Failure::Reached(e),
                            failure => failure,
                        });
                    }
                    // The store refused the bytes it got. If the file no longer
                    // matches what was signed, it changed under the upload.
                    let refused = status == reqwest::StatusCode::BAD_REQUEST
                        && BODY_MISMATCH.iter().any(|code| body.contains(code));
                    let why = match refused {
                        true => aside(changed(file, size, &digest, attempt_timeout)).await,
                        false => None,
                    };
                    if let Some(why) = why {
                        let path = file.display();
                        report!("S3 PUT {key}: {path} {why} ({status})");
                        return Err(blame(true, store_failed, reached));
                    }
                    // An answer about the body can be the file's failure, and
                    // is retried like the file's failures below.
                    let cause = seen.answered(size, status, &body, began, answered);
                    if let Some(cause) = cause {
                        if !last {
                            continue;
                        }
                        let path = file.display();
                        report!("S3 PUT {key}: reading {path} failed: {cause} ({status})");
                        return Err(blame(true, store_failed, reached));
                    }
                    store_failed = true;
                    let retryable = status.is_server_error()
                        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
                        || status == reqwest::StatusCode::REQUEST_TIMEOUT
                        || (status == reqwest::StatusCode::BAD_REQUEST
                            && (body.contains("RequestTimeout") || body.contains("SlowDown")));
                    if retryable && !last {
                        continue;
                    }
                    // Not the body: it can echo what the request carried.
                    report!("S3 PUT {key} failed ({status})");
                    return Err(StoreError::Storage.into());
                }
                Ok(Err(error)) => {
                    // Retried either way. The file failed if a read did, or
                    // if it ended short of its signed size.
                    let cause = noted(&source).local_failure(size);
                    store_failed |= cause.is_none();
                    if !last {
                        continue;
                    }
                    // The error's URL is the presigned PUT, signature and all.
                    let error = error.without_url();
                    if let Some(cause) = &cause {
                        let path = file.display();
                        report!("S3 PUT {key}: reading {path} failed: {cause} ({error})");
                    } else {
                        report!("S3 PUT {key} failed: {error}");
                    }
                    return Err(blame(cause.is_some(), store_failed, reached));
                }
                Err(_) => {
                    // An attempt that spent most of its time waiting on its
                    // file timed out because of the file.
                    let local = noted(&source).waited() > attempt_timeout / 2;
                    store_failed |= !local;
                    if !last {
                        continue;
                    }
                    let path = file.display();
                    let waited = if local {
                        format!(", mostly reading {path}")
                    } else {
                        String::new()
                    };
                    report!(
                        "S3 PUT {key} timed out after {}s{waited}",
                        attempt_timeout.as_secs()
                    );
                    return Err(blame(local, store_failed, reached));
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
        self.sign(key, seconds, |s| &s.internal).await
    }
    pub async fn public_get(&self, key: &str, seconds: u64) -> Result<Option<String>, StoreError> {
        self.sign(key, seconds, |s| &s.public).await
    }
    async fn sign(
        &self,
        key: &str,
        seconds: u64,
        select: impl FnOnce(&S3Clients) -> &AmazonS3,
    ) -> Result<Option<String>, StoreError> {
        use object_store::signer::Signer;
        // Local callers turn None into a transfer ticket. Check paths first.
        let path = Self::path(key)?;
        let Self::S3(s) = self else { return Ok(None) };
        let client = select(s);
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

/// The shortest file stall that can make a store give up on an idle upload.
/// S3 doesn't document its idle timeout; a store's must be far longer than
/// this for slow clients to work, and a brief network resume far shorter.
const STALL: std::time::Duration = std::time::Duration::from_secs(5);

/// S3 errors for a body that doesn't match what was signed: its checksum or
/// its length.
const BODY_MISMATCH: [&str; 4] = [
    "BadDigest",
    "XAmzContentSHA256Mismatch",
    "XAmzContentChecksumMismatch",
    "IncompleteBody",
];

/// What a multipart upload's writer buffers before it starts the upload in
/// the store. A smaller file goes up in one put when the writer shuts down.
const MULTIPART_AFTER: usize = 10 * 1024 * 1024;

/// A multipart upload's file failed to read after `written` bytes went to
/// the writer: timed only once the writer had started the upload in the
/// store, which it does when a put brings it to `MULTIPART_AFTER`.
fn read_failed(written: usize, e: std::io::Error) -> Failure {
    match written >= MULTIPART_AFTER {
        true => Failure::Reached(e.into()),
        false => Failure::local(e),
    }
}

/// Why a file no longer matches the size and SHA-256 it was signed with, if
/// it doesn't. A file that can't be read again, or not `within` that time,
/// counts as changed.
async fn changed(
    file: &std::path::Path,
    size: u64,
    digest: &[u8; 32],
    within: std::time::Duration,
) -> Option<&'static str> {
    const CHANGED: &str = "changed after it was hashed";
    const UNREADABLE: &str = "can't be read again";
    let check = async {
        // A new size needs no reread.
        let Ok(meta) = tokio::fs::metadata(file).await else {
            return Some(UNREADABLE);
        };
        if meta.len() != size {
            return Some(CHANGED);
        }
        let Ok((now, sha256)) = hash_file(file).await else {
            return Some(UNREADABLE);
        };
        (now != size || sha256 != hex::encode(digest)).then_some(CHANGED)
    };
    in_time(check, within).await
}

/// A file check's answer, if it gives one `within` its time. One that can't
/// finish in time counts the file as changed.
async fn in_time(
    check: impl Future<Output = Option<&'static str>>,
    within: std::time::Duration,
) -> Option<&'static str> {
    let checked = tokio::time::timeout(within, check).await;
    checked.unwrap_or(Some("can't be read again in time"))
}

/// An upload's source file as a request body, stopped at its signed size so
/// that a file that grew sends the same bytes over HTTP/1 and HTTP/2.
/// reqwest reports the file's own failures like the network's, so the file
/// notes what it saw.
struct Source<S> {
    bytes: S,
    /// Signed bytes still to send.
    left: u64,
    state: Arc<std::sync::Mutex<SourceState>>,
}

#[derive(Clone, Default)]
struct SourceState {
    sent: u64,
    ended: bool,
    error: Option<String>,
    /// Time spent waiting on the file's reads.
    waited: std::time::Duration,
    /// When the read in progress began.
    reading: Option<Instant>,
    /// When the file last gave bytes.
    gave: Option<Instant>,
}

impl<S> Source<S> {
    fn new(bytes: S, size: u64) -> Self {
        Self {
            bytes,
            left: size,
            state: Arc::default(),
        }
    }
}

impl SourceState {
    /// Why the file, not the store, failed the attempt, if it did: a read
    /// failed, or the file ended short of its signed size. A file that grew
    /// still sent its signed bytes, since its stream stops at them.
    fn local_failure(&self, size: u64) -> Option<String> {
        match &self.error {
            Some(error) => Some(error.clone()),
            None if self.ended && self.sent < size => {
                Some(format!("{} of its {size} signed bytes", self.sent))
            }
            None => None,
        }
    }
    /// Why the file, not the store, made the store answer `status` at
    /// `at`, if it did. Only a 400 about the body can be the file's: one
    /// refusing the bytes it got, or a RequestTimeout, the store's complaint
    /// that the connection sat idle, while the file held the upload up.
    fn answered(
        &self,
        size: u64,
        status: reqwest::StatusCode,
        body: &str,
        began: Instant,
        at: Instant,
    ) -> Option<String> {
        if status != reqwest::StatusCode::BAD_REQUEST {
            return None;
        }
        if BODY_MISMATCH.iter().any(|code| body.contains(code)) {
            return self.local_failure(size);
        }
        if !body.contains("RequestTimeout") {
            return None;
        }
        let stall = self.stall(began, at);
        let stalled = || stall.map(|stall| format!("it stalled for {}s", stall.as_secs()));
        self.local_failure(size).or_else(stalled)
    }
    /// How long the file had held the upload up at `at`, if it had: a read
    /// was waiting on it, for at least `STALL` and for most of the time since
    /// the file last gave bytes, or since the attempt `began`. A client held
    /// up by the network instead isn't reading the file.
    fn stall(&self, began: Instant, at: Instant) -> Option<std::time::Duration> {
        let reading = at.saturating_duration_since(self.reading?);
        let since = at.saturating_duration_since(self.gave.unwrap_or(began));
        (reading >= STALL && reading > since / 2).then_some(reading)
    }
    /// Time spent waiting on the file, counting a read still in progress.
    fn waited(&self) -> std::time::Duration {
        let reading = self.reading.map(|since| since.elapsed());
        self.waited + reading.unwrap_or_default()
    }
}

impl<S> Source<S> {
    fn state(&self) -> Arc<std::sync::Mutex<SourceState>> {
        self.state.clone()
    }
}

/// A lock on a file's state that a panicked holder can't poison.
fn noted(state: &std::sync::Mutex<SourceState>) -> std::sync::MutexGuard<'_, SourceState> {
    state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl<S: Stream<Item = std::io::Result<bytes::Bytes>> + Unpin> Stream for Source<S> {
    type Item = std::io::Result<bytes::Bytes>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.left == 0 {
            return Poll::Ready(None);
        }
        let mut poll = this.bytes.poll_next_unpin(cx);
        if let Poll::Ready(Some(Ok(bytes))) = &mut poll {
            bytes.truncate(this.left.min(bytes.len() as u64) as usize);
            this.left -= bytes.len() as u64;
        }
        let mut state = noted(&this.state);
        match &poll {
            Poll::Pending => {
                state.reading.get_or_insert_with(Instant::now);
            }
            Poll::Ready(read) => {
                if let Some(since) = state.reading.take() {
                    state.waited += since.elapsed();
                }
                match read {
                    Some(Ok(bytes)) => {
                        state.sent += bytes.len() as u64;
                        state.gave = Some(Instant::now());
                    }
                    Some(Err(error)) => state.error = Some(error.to_string()),
                    None => state.ended = true,
                }
            }
        }
        drop(state);
        poll
    }
}

const S3_SINGLE_PUT_MAX_BYTES: u64 = 5 * 1024 * 1024 * 1024;

/// The store's refusal of an upload attempt: its status, when it came, what
/// the file had done by then, and its error body.
struct Refusal {
    status: reqwest::StatusCode,
    at: Instant,
    seen: SourceState,
    body: String,
}

/// Reads a refusal, copying the file's state before the error body: the
/// file's read can finish while the body arrives, and the verdict on a
/// stall is about when the store answered.
async fn refusal(resp: reqwest::Response, source: &std::sync::Mutex<SourceState>) -> Refusal {
    let (status, at) = (resp.status(), Instant::now());
    let seen = noted(source).clone();
    let body = read_error_body(resp).await;
    Refusal {
        status,
        at,
        seen,
        body,
    }
}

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
            self.open()?.copy(&from, &to).await.map_err(failure)
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    /// Reach a loopback fake store directly, whatever HTTP_PROXY says: a
    /// configured proxy stops reqwest reading it, and this one is bypassed.
    fn direct(builder: AmazonS3Builder) -> AmazonS3Builder {
        builder
            .with_proxy_url("http://127.0.0.1:9")
            .with_proxy_excludes("127.0.0.1,localhost,::1")
    }

    #[test]
    fn history_reads_distinguish_transport_failures_from_decode_errors() {
        use object_store::client::{HttpError, HttpErrorKind::*};
        let classify = |kind| {
            history_failure(object_store::Error::Generic {
                store: "test",
                source: Box::new(HttpError::new(kind, std::io::Error::other("fixture"))),
            })
            .into_error()
        };
        for kind in [Connect, Request, Timeout, Interrupted] {
            assert!(matches!(classify(kind), StoreError::Unavailable));
        }
        for kind in [Decode, Unknown] {
            assert!(matches!(classify(kind), StoreError::Storage));
        }
    }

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
        let unopened = Failure::Unopened(StoreError::Storage);
        let _ = observe::<()>("test-unopened", async { Err(unopened) }).await;
        let reached = Failure::Reached(StoreError::Storage);
        let _ = observe::<()>("test-reached", async { Err(reached) }).await;
        // A missing bucket counts, though its caller sees only NotFound.
        let gone = |body: &str| object_store::Error::NotFound {
            path: "ws/a".into(),
            source: format!("404 Not Found: {body}").into(),
        };
        for body in [
            "<Error><Code>NoSuchBucket</Code></Error>",
            "<Error><Code>\n  NoSuchBucket\n</Code></Error>",
            "<Error><Code>NoSuchKey</Code><Details><Error><Code>NoSuchBucket</Code></Error></Details></Error>",
            "<Error><Code>NoSuchBucket</Code></Error> (retry info)",
            "<Error><Code>NoSuchBucket</Code></Error> (proxy -> storage)",
            "<Error><Code>NoSuchBucket</Code></Error> (see <https://docs/x>)",
            "<!DOCTYPE Error><Error><Code>NoSuchBucket</Code></Error>",
            "<Error><Code>NoSuchBucket</Code>",
            "<Envelope><Error><Code>NoSuchBucket</Code></Error></Envelope>",
            "<Error><Details><Error><Code>NoSuchBucket</Code></Error></Details></Error>",
            "<Error><Code>NotFound</Code><Details><Error><Code>NoSuchBucket</Code></Error></Details></Error>",
            "<Error><Details><Code>NoSuchBucket</Code></Details></Error>",
            "<Error><Code><![CDATA[NoSuchBucket]]></Code></Error>",
            "<Error><Code>NoSuch<!-- comment -->Bucket</Code></Error>",
        ] {
            assert!(matches!(failure(gone(body)), Failure::UnexpectedNotFound), "{body}");
        }
        for body in [
            "<Error><Code>NoSuchKey</Code></Error>",
            "<Error><Code>NoSuchKey</Code><!-- <Code>NoSuchBucket</Code> --></Error>",
            "<Error><Code>NoSuchKey</Code><!-- <Code>NoSuchBucket</Code> --></Error> (retry info)",
            "<Error><Code>NoSuchKey</Code><Message><Code>NoSuchBucket</Code></Message></Error>",
            "<Error><Code>NoSuchKey</Code><Message><![CDATA[<Code>NoSuchBucket</Code>]]></Message></Error>",
            "<Envelope><!-- <Error><Code>NoSuchBucket</Code></Error> --></Envelope>",
            "<Error><Code>NotFound</Code><Details><![CDATA[<Error><Code>NoSuchBucket</Code></Error>]]></Details></Error>",
        ] {
            assert!(matches!(failure(gone(body)), Failure::Store(StoreError::NotFound)), "{body}");
        }
        let missing = observe::<()>("test-no-bucket", async { Err(Failure::UnexpectedNotFound) });
        assert!(matches!(missing.await, Err(StoreError::NotFound)));
        assert_eq!(count("test-no-bucket"), (1, 1));
        // A put or a listing gets a 404 only from a missing bucket.
        let missing = StoreError::NotFound;
        assert!(unexpected(PUT, &missing) && unexpected(LIST_OLDER, &missing));
        assert!(!unexpected("head", &missing) && !unexpected("copy", &missing));
        // Through the call paths too. Other tests use these ops, so only a rise is certain.
        let errors = |op| crate::metrics::storage_ops().errors.get(op).copied();
        let (put, list) = (errors(PUT), errors(LIST_OLDER));
        let _ = observe::<()>(PUT, async { Err(StoreError::NotFound.into()) }).await;
        let gone = object_store::Error::NotFound {
            path: "ws".into(),
            source: "404".into(),
        };
        let listing = pages(
            vec![futures_util::stream::iter([Err(gone)]).boxed()],
            LIST_OLDER,
            false,
        );
        assert_eq!(listing.collect::<Vec<_>>().await.len(), 1);
        assert!(errors(PUT) > put && errors(LIST_OLDER) > list);
        // A caller that gives up for its own reasons says nothing about the store.
        let cancelled = observe::<()>("test-cancelled", std::future::pending());
        assert!(tokio::time::timeout(Duration::from_millis(10), cancelled)
            .await
            .is_err());
        assert_eq!(count("test-ok"), (1, 0));
        assert_eq!(count("test-missing"), (1, 0));
        assert_eq!(count("test-local"), (0, 0));
        assert_eq!(count("test-store"), (1, 1));
        // A store that couldn't be opened made no request to time.
        assert_eq!(count("test-unopened"), (0, 1));
        // A local failure after reaching the store is timed, not counted.
        assert_eq!(count("test-reached"), (1, 0));
        // A call its caller gave up on has no outcome: cancelled, not timed.
        assert_eq!(count("test-cancelled"), (0, 0));
        let cancelled = crate::metrics::storage_ops().cancelled;
        assert_eq!(cancelled.get("test-cancelled"), Some(&1));
        assert_eq!(cancelled.get("test-ok"), None);

        // A source file that is gone is not a storage failure.
        let dir = tempfile::tempdir().unwrap();
        let objects = Objects::local(dir.path().into());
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
        let listing = pages(vec![empty(), empty(), empty()], "test-list", false);
        assert_eq!(listing.collect::<Vec<_>>().await.len(), 0);
        assert_eq!(count("test-list"), (3, 0));
        // An error with no wait before it counts, with no duration.
        let broken = futures_util::stream::iter([Err(object_store::Error::NotImplemented)]);
        let listing = pages(vec![broken.boxed()], "test-list-error", false);
        assert_eq!(listing.collect::<Vec<_>>().await.len(), 1);
        assert_eq!(count("test-list-error"), (0, 1));
        // A directory's walk of a prefix is one call, however its entries
        // arrived, and one dropped before its end is cancelled.
        let entries = || {
            let meta = |key: &str| ObjectMeta {
                location: Path::from(key),
                last_modified: Default::default(),
                size: 1,
                e_tag: None,
                version: None,
            };
            futures_util::stream::iter([Ok(meta("ws/a")), Ok(meta("ws/b"))]).boxed()
        };
        let walks = pages(vec![entries(), empty(), entries()], "test-walk", true);
        assert_eq!(walks.collect::<Vec<_>>().await.len(), 4);
        assert_eq!(count("test-walk"), (3, 0));
        let mut walk = pages(vec![entries()], "test-walk-dropped", true);
        assert!(walk.next().await.is_some());
        drop(walk);
        assert_eq!(count("test-walk-dropped"), (0, 0));
        let cancelled = crate::metrics::storage_ops().cancelled;
        assert_eq!(cancelled.get("test-walk-dropped"), Some(&1));
    }

    /// A fake S3 that answers each PUT with the next of `replies`, after
    /// running `before` on the request number, and hangs once they run out.
    async fn fake_store(
        replies: Vec<&'static str>,
        before: impl Fn(usize) + Send + 'static,
    ) -> Objects {
        fake_store_keeping(replies, before).await.0
    }

    /// Bodies a fake S3 received, in order.
    type Received = Arc<std::sync::Mutex<Vec<Vec<u8>>>>;

    /// `fake_store`, keeping the body of each request it gets.
    async fn fake_store_keeping(
        replies: Vec<&'static str>,
        before: impl Fn(usize) + Send + 'static,
    ) -> (Objects, Received) {
        use tokio::io::AsyncWriteExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let received = Received::default();
        let kept = received.clone();
        tokio::spawn(async move {
            let mut open = Vec::new();
            for n in 0.. {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let mut body = read_request(&mut socket).await;
                // Bytes past the Content-Length can come in a later read.
                let mut more = [0; 64 * 1024];
                let late = std::time::Duration::from_millis(100);
                let read = tokio::io::AsyncReadExt::read(&mut socket, &mut more);
                if let Ok(Ok(read)) = tokio::time::timeout(late, read).await {
                    body.extend_from_slice(&more[..read]);
                }
                kept.lock().unwrap().push(body);
                before(n);
                if let Some(reply) = replies.get(n) {
                    let _ = socket.write_all(reply.as_bytes()).await;
                }
                open.push(socket);
            }
        });
        let builder = AmazonS3Builder::new()
            .with_access_key_id("fixture")
            .with_secret_access_key("fixture")
            .with_region("us-east-1")
            .with_bucket_name("grad")
            .with_allow_http(true)
            .with_endpoint(format!("http://{addr}"));
        (Objects::s3(direct(builder), None).unwrap(), received)
    }

    /// Reads a request through its body, or until the client stops sending,
    /// and returns what came after its headers, extra bytes in the same
    /// reads included.
    async fn read_request(socket: &mut tokio::net::TcpStream) -> Vec<u8> {
        use tokio::io::AsyncReadExt;
        let mut got = Vec::new();
        let mut buf = [0; 64 * 1024];
        let body =
            |got: &[u8], end: Option<usize>| end.map_or(Vec::new(), |end| got[end + 4..].to_vec());
        loop {
            let end = got.windows(4).position(|w| w == b"\r\n\r\n");
            if let Some(end) = end {
                let head = String::from_utf8_lossy(&got[..end]).to_ascii_lowercase();
                let length = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .and_then(|length| length.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if got.len() >= end + 4 + length {
                    return body(&got, Some(end));
                }
            }
            match socket.read(&mut buf).await {
                Ok(0) | Err(_) => return body(&got, end),
                Ok(read) => got.extend_from_slice(&buf[..read]),
            }
        }
    }

    async fn upload(
        objects: &Objects,
        file: &std::path::Path,
        signed: &[u8],
    ) -> Result<(), Failure> {
        use sha2::{Digest, Sha256};
        let Objects::S3(clients) = objects else {
            unreachable!()
        };
        let digest = upload::digest(&hex::encode(Sha256::digest(signed))).unwrap();
        let path = Objects::path("artifacts/ws/a").unwrap();
        let size = signed.len() as u64;
        let put = objects.put_file_s3_single(clients, path, file, size, digest);
        tokio::time::timeout(std::time::Duration::from_secs(30), put)
            .await
            .expect("the upload hung")
    }

    const UNAVAILABLE: &str =
        "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

    #[tokio::test]
    async fn an_upload_keeps_the_store_s_failure_when_its_file_fails_later() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("part");
        std::fs::write(&file, b"bytes").unwrap();
        // The store fails the first attempt, then the file is gone for the retry.
        let gone = file.clone();
        let objects = fake_store(vec![UNAVAILABLE], move |n| {
            if n == 0 {
                let _ = std::fs::remove_file(&gone);
            }
        })
        .await;
        let result = upload(&objects, &file, b"bytes").await;
        assert!(
            matches!(result, Err(Failure::Store(_))),
            "{}",
            kind(&result)
        );
    }

    #[tokio::test]
    async fn an_upload_whose_file_grew_sends_its_signed_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("part");
        std::fs::write(&file, b"bytes and more").unwrap();
        // The upload stops at the signed size, so the store gets a whole
        // request of the signed bytes and stores them.
        let ok = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let (objects, received) = fake_store_keeping(vec![ok], |_| ()).await;
        let result = upload(&objects, &file, b"bytes").await;
        assert!(result.is_ok(), "{}", kind(&result));
        assert_eq!(*received.lock().unwrap(), [b"bytes".to_vec()]);
    }

    #[tokio::test]
    async fn an_upload_keeps_the_store_s_failure_when_its_file_grew() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("part");
        // Longer than signed: the client still sends the signed bytes, so
        // the store's 503 is its own failure.
        std::fs::write(&file, b"bytes and more").unwrap();
        // Then the file is gone for the retry, which keeps the 503's blame.
        let gone = file.clone();
        let objects = fake_store(vec![UNAVAILABLE], move |n| {
            if n == 0 {
                let _ = std::fs::remove_file(&gone);
            }
        })
        .await;
        let result = upload(&objects, &file, b"bytes").await;
        assert!(
            matches!(result, Err(Failure::Store(_))),
            "{}",
            kind(&result)
        );
    }

    #[test]
    fn a_multipart_upload_reaches_the_store_once_its_writer_starts_it() {
        let failed = |written| Err(read_failed(written, std::io::Error::other("EIO")));
        // Read in 1 MiB chunks, but buffered until the writer holds 10 MiB.
        assert_eq!(kind(&failed(5 << 20)), "local");
        assert_eq!(kind(&failed(MULTIPART_AFTER - 1)), "local");
        assert_eq!(kind(&failed(MULTIPART_AFTER)), "reached");
    }

    #[tokio::test]
    async fn s3_delete_accepts_only_an_explicit_missing_key() {
        for (body, deleted) in [
            ("<Error><Code>NoSuchBucket</Code></Error>", false),
            ("<Error><Code>NoSuchKey</Code><Details><Error><Code>NoSuchBucket</Code></Error></Details></Error>", false),
            ("<Error><Code>NoSuchKey</Code></Error> <Error", false),
            ("<Error><Code>NoSuchKey</Code></Error> (<Error><Code>NoSuchBucket</Code></Error>)", false),
            ("<Error><Code>NoSuchKey</Code></Error> (<Code>NoSuchBucket</Code>) (retry info)", false),
            ("<Error><Code>NoSuchKey</Code></Error> (unfinished (retry info)", false),
            ("<!DOCTYPE Error><Error><Code>NoSuchKey</Code></Error>", false),
            ("", false),
            ("<html><!-- <Code>NoSuchKey</Code> --></html>", false),
            ("<Other><Code>NoSuchKey</Code></Other>", false),
            ("<Error><Details><Error><Code>NoSuchKey</Code></Error></Details></Error>", false),
            ("<Error><Details><Code>NoSuchKey</Code></Details></Error>", false),
            ("<Error><Code invalid=>NoSuchKey</Code></Error>", false),
            ("<Error><Code>NoSuchKey</Code><Message invalid=>Gone</Message></Error>", false),
            ("<Error><Code>NoSuchKey<Other/></Code></Error>", false),
            ("<Error><Code>NoSuchKey</Code><Code>Other</Code></Error>", false),
            ("<Error><Code>NoSuchKey</Code>", false),
            ("<Error><Code>NoSuchKey</Code></Error><Other/>", false),
            ("<Error><Code>NoSuchKey</Code></Error>", true),
            ("<Error><Code>NoSuchKey</Code><Message><Code>NoSuchBucket</Code></Message></Error>", true),
            ("<Error><Code>NoSuchKey</Code></Error> (proxy -> storage)", true),
            ("<Error><Code>NoSuchKey</Code></Error> (retry info) (proxy -> storage)", true),
            ("<Error><Code>NoSuchKey</Code></Error><!-- proxy -> storage --> (retry info)", true),
            ("<Error><Code>NoSuchKey</Code></Error> (see <https://docs/x> (retry))", true),
            ("<Error><Code>NoSuchKey</Code></Error><!-- (proxy -> storage) -->", true),
            ("<Error><Code>\n  NoSuchKey\n</Code></Error>", true),
            ("<Error><Code>\tNoSuch<!-- split -->Key </Code></Error> (retry info)", true),
            ("<Error><Code><![CDATA[NoSuchKey]]></Code></Error>", true),
            ("<Error><Code><!-- missing -->NoSuchKey</Code></Error>", true),
            ("<Error><Code>NoSuch<?note key?>Key</Code></Error>", true),
            ("<Error><Code>NoSuchKey<!-- comment -->Extra</Code></Error>", false),
            ("<?xml version='1.0'?>\n<Error><Code>NoSuchKey</Code><Message>Gone</Message></Error>\n", true),
        ] {
            let reply = format!(
                "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let objects = fake_store(vec![reply.leak()], |_| ()).await;
            let errors = || crate::metrics::storage_ops().errors.get("delete").copied();
            let before = errors();
            let result = objects.delete("ws/file").await;
            assert_eq!(result.is_ok(), deleted, "{body}: {result:?}");
            if !deleted {
                assert!(matches!(result, Err(StoreError::NotFound)), "{body}");
                assert!(errors() > before, "{body}");
            }
        }
    }

    #[tokio::test]
    async fn a_multipart_upload_to_a_missing_bucket_fails_on_the_store() {
        let body = "<Error><Code>NoSuchBucket</Code></Error>";
        let reply = format!(
            "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let reply: &'static str = reply.leak();
        // A small file fails at shutdown, a large one on starting its
        // multipart upload. Each is counted, and Storage for the caller,
        // which fails a training run whose artifact can't be published.
        for (op, size) in [
            ("test-put-no-bucket", 5),
            ("test-put-no-bucket-large", MULTIPART_AFTER + 1),
        ] {
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), vec![0; size]).unwrap();
            let objects = fake_store(vec![reply], |_| ()).await;
            let path = Objects::path("artifacts/ws/a").unwrap();
            let put = objects.put_file_multipart(path, file.path());
            let result = observe(op, put).await;
            assert!(
                matches!(result, Err(StoreError::Storage)),
                "{op}: {result:?}"
            );
            let errors = crate::metrics::storage_ops().errors;
            assert_eq!(errors.get(op), Some(&1), "{op}");
        }
    }

    #[tokio::test]
    async fn a_call_s_diagnostics_are_left_out_of_its_duration() {
        use std::time::Duration;
        let result = observe("test-aside", async {
            aside(tokio::time::sleep(Duration::from_millis(300))).await;
            Ok::<_, Failure>(())
        })
        .await;
        assert!(result.is_ok());
        let ops = crate::metrics::storage_ops();
        let timed = &ops.durations["test-aside"];
        assert_eq!(timed.count, 1);
        assert!(timed.sum < 0.2, "timed {}s", timed.sum);
    }

    #[tokio::test]
    async fn a_file_with_another_size_or_digest_has_changed() {
        use sha2::{Digest, Sha256};
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("part");
        std::fs::write(&file, b"bytes").unwrap();
        let digest: [u8; 32] = Sha256::digest(b"bytes").into();
        let time = Duration::from_secs(30);
        let changed_after = Some("changed after it was hashed");
        assert_eq!(changed(&file, 5, &digest, time).await, None);
        assert_eq!(changed(&file, 6, &digest, time).await, changed_after);
        assert_eq!(changed(&file, 5, &[0; 32], time).await, changed_after);
        let gone = dir.path().join("gone");
        let unreadable = Some("can't be read again");
        assert_eq!(changed(&gone, 5, &digest, time).await, unreadable);
    }

    /// A check that never answers, like a read of a storage mount that
    /// stopped answering.
    #[tokio::test]
    async fn a_file_that_cannot_be_reread_in_time_has_changed() {
        use std::time::Duration;
        let within = Duration::from_millis(50);
        let stalled = in_time(std::future::pending(), within);
        let checked = tokio::time::timeout(Duration::from_secs(10), stalled).await;
        assert_eq!(checked, Ok(Some("can't be read again in time")));
        assert_eq!(in_time(async { None }, within).await, None);
        assert_eq!(in_time(async { Some("x") }, within).await, Some("x"));
    }

    #[tokio::test]
    async fn an_upload_whose_file_changed_is_the_file_s_failure() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("part");
        let digest = "HTTP/1.1 400 Bad Request\r\nContent-Length: 29\r\nConnection: close\r\n\r\n<Error><Code>BadDigest</Code>";
        // Rewritten after it was hashed: S3 refuses the checksum.
        std::fs::write(&file, b"other").unwrap();
        let objects = fake_store(vec![digest], |_| ()).await;
        let result = upload(&objects, &file, b"bytes").await;
        assert!(
            matches!(result, Err(Failure::Reached(_))),
            "{}",
            kind(&result)
        );
        // The same refusal for an unchanged file is the store's.
        std::fs::write(&file, b"bytes").unwrap();
        let objects = fake_store(vec![digest], |_| ()).await;
        let result = upload(&objects, &file, b"bytes").await;
        assert!(
            matches!(result, Err(Failure::Store(_))),
            "{}",
            kind(&result)
        );
        // Truncated after it was hashed: the body ends short of its signed size.
        std::fs::write(&file, b"byt").unwrap();
        let objects = fake_store(vec![], |_| ()).await;
        let result = upload(&objects, &file, b"bytes").await;
        assert!(
            matches!(result, Err(Failure::Reached(_))),
            "{}",
            kind(&result)
        );
    }

    #[test]
    fn a_source_tells_the_file_s_failures_from_the_store_s() {
        use std::time::Duration;
        let state = |sent, ended, error: Option<&str>| SourceState {
            sent,
            ended,
            error: error.map(str::to_owned),
            ..SourceState::default()
        };
        assert!(state(5, true, None).local_failure(5).is_none());
        // Cut off mid-send by the network: the file hadn't ended.
        assert!(state(2, false, None).local_failure(5).is_none());
        assert!(state(2, true, None).local_failure(5).is_some());
        // A file that grew still sent its signed bytes.
        assert!(state(7, false, None).local_failure(5).is_none());
        assert!(state(2, false, Some("EIO")).local_failure(5).is_some());
        // Only a 400 about the body can be the file's.
        let (bad, unavailable) = (
            reqwest::StatusCode::BAD_REQUEST,
            reqwest::StatusCode::SERVICE_UNAVAILABLE,
        );
        let now = Instant::now();
        let (began, failed) = (now - Duration::from_secs(600), state(2, false, Some("EIO")));
        let answered =
            |state: &SourceState, status, body| state.answered(5, status, body, began, now);
        assert!(answered(&failed, bad, "<Code>IncompleteBody</Code>").is_some());
        assert!(answered(&failed, unavailable, "").is_none());
        assert!(answered(&failed, bad, "<Code>InvalidArgument</Code>").is_none());
        let grew = state(7, false, None);
        assert!(answered(&grew, bad, "<Code>BadDigest</Code>").is_none());
        // A RequestTimeout is the file's if a read had held the upload up
        // since the file last gave bytes, however long the attempt ran.
        let timeout = "<Code>RequestTimeout</Code>";
        assert!(answered(&state(2, false, None), bad, timeout).is_none());
        let stalled = SourceState {
            reading: Some(now - Duration::from_secs(25)),
            gave: Some(now - Duration::from_secs(26)),
            ..SourceState::default()
        };
        assert!(answered(&stalled, bad, timeout).is_some());
        assert!(answered(&stalled, unavailable, timeout).is_none());
        // A read pending a moment, after the file gave a chunk as the network
        // resumed, isn't: a stall that idles the store lasts seconds.
        let brief = SourceState {
            reading: Some(now - Duration::from_millis(1)),
            gave: Some(now - Duration::from_micros(1500)),
            ..SourceState::default()
        };
        assert!(answered(&brief, bad, timeout).is_none());
        // A read just begun after the network held the client up isn't.
        let held = SourceState {
            reading: Some(now - Duration::from_millis(10)),
            gave: Some(now - Duration::from_secs(20)),
            waited: Duration::from_secs(400),
            ..SourceState::default()
        };
        assert!(answered(&held, bad, timeout).is_none());
        // The verdict needs the file's state from when the store answered,
        // which `refusal` keeps: the same read, finished, is no stall.
        let mut later = stalled.clone();
        (later.reading, later.gave) = (None, Some(now));
        assert!(answered(&later, bad, timeout).is_none());
        assert!(answered(&stalled, bad, timeout).is_some());
        // A read still in progress counts toward the wait on the file.
        let mut waiting = SourceState {
            waited: Duration::from_secs(10),
            ..SourceState::default()
        };
        assert_eq!(waiting.waited(), Duration::from_secs(10));
        waiting.reading = Some(Instant::now() - Duration::from_secs(5));
        assert!(waiting.waited() >= Duration::from_secs(15));
    }

    #[tokio::test]
    async fn a_source_stops_at_its_signed_size() {
        let chunks = |chunks: Vec<&'static [u8]>| {
            futures_util::stream::iter(chunks.into_iter().map(|c| Ok(bytes::Bytes::from(c))))
        };
        // A file that grew sends only its signed bytes.
        let grew = Source::new(chunks(vec![b"byt", b"es and more"]), 5);
        let state = grew.state();
        let sent: Vec<_> = grew.map(Result::unwrap).collect().await;
        assert_eq!(sent.concat(), b"bytes");
        assert!(noted(&state).local_failure(5).is_none());
        // One that ended short is still the file's failure.
        let short = Source::new(chunks(vec![b"byt"]), 5);
        let state = short.state();
        assert_eq!(short.collect::<Vec<_>>().await.len(), 1);
        assert!(noted(&state).local_failure(5).is_some());
    }

    #[tokio::test]
    async fn a_refusal_keeps_the_file_s_state_from_when_the_store_answered() {
        use std::time::Duration;
        let stalled = SourceState {
            reading: Some(Instant::now() - Duration::from_secs(25)),
            ..SourceState::default()
        };
        let source = Arc::new(std::sync::Mutex::new(stalled));
        // The file's read finishes while the error body arrives.
        let finishes = source.clone();
        let body = futures_util::stream::once(async move {
            let mut state = noted(&finishes);
            (state.reading, state.gave) = (None, Some(Instant::now()));
            drop(state);
            Ok::<_, std::io::Error>(bytes::Bytes::from_static(b"<Code>RequestTimeout</Code>"))
        });
        let resp = http::Response::builder()
            .status(400)
            .body(reqwest::Body::wrap_stream(body))
            .unwrap();
        let refused = refusal(reqwest::Response::from(resp), &source).await;
        assert!(refused.seen.reading.is_some());
        assert!(noted(&source).reading.is_none());
        assert_eq!(refused.body, "<Code>RequestTimeout</Code>");
    }

    fn kind(result: &Result<(), Failure>) -> &'static str {
        match result {
            Ok(()) => "ok",
            Err(Failure::Store(_)) => "store",
            Err(Failure::Local(_)) => "local",
            Err(Failure::UnexpectedNotFound) => "unexpected not found",
            Err(Failure::Unopened(_)) => "unopened",
            Err(Failure::Reached(_)) => "reached",
        }
    }

    #[tokio::test]
    async fn an_upload_dropped_after_a_failed_attempt_is_not_counted() {
        use sha2::{Digest, Sha256};
        use std::time::Duration;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (retried, retry) = tokio::sync::oneshot::channel();
        // How far the fake store got, for the failure messages.
        let stage = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let reached = stage.clone();
        tokio::spawn(async move {
            // The first attempt gets a 503, and the retry is left hanging.
            let (mut first, _) = listener.accept().await.unwrap();
            reached.store(1, Ordering::Relaxed);
            let _ = first.read(&mut [0; 64 * 1024]).await;
            let unavailable = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            first.write_all(unavailable.as_bytes()).await.unwrap();
            reached.store(2, Ordering::Relaxed);
            let (_retry, _) = listener.accept().await.unwrap();
            let _ = retried.send(());
            std::future::pending::<()>().await;
        });
        let at = || match stage.load(Ordering::Relaxed) {
            0 => "before the first request",
            1 => "the first request",
            _ => "its 503, awaiting the retry",
        };
        let builder = AmazonS3Builder::new()
            .with_access_key_id("fixture")
            .with_secret_access_key("fixture")
            .with_region("us-east-1")
            .with_bucket_name("grad")
            .with_allow_http(true)
            .with_endpoint(format!("http://{addr}"));
        let builder = direct(builder);
        let objects = Objects::s3(builder, None).unwrap();
        let Objects::S3(clients) = &objects else {
            unreachable!()
        };
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), b"bytes").unwrap();
        let digest = upload::digest(&hex::encode(Sha256::digest(b"bytes"))).unwrap();
        // Dropped mid-retry, as a lost lease drops it: the caller gave up.
        let path = Objects::path("artifacts/ws/a").unwrap();
        let upload = observe(
            "test-dropped-upload",
            objects.put_file_s3_single(clients, path, file.path(), 5, digest),
        );
        // Cancelled only once the 503 was retried. The timeout only fails the test.
        let dropped = async {
            tokio::select! {
                result = upload => panic!("the upload ended at {}: {result:?}", at()),
                accepted = retry => {
                    accepted.unwrap_or_else(|_| panic!("the fake store stopped at {}", at()));
                }
            }
        };
        tokio::time::timeout(Duration::from_secs(10), dropped)
            .await
            .unwrap_or_else(|_| panic!("timed out at {}", at()));
        let ops = crate::metrics::storage_ops();
        assert_eq!(ops.cancelled.get("test-dropped-upload"), Some(&1));
        assert!(!ops.durations.contains_key("test-dropped-upload"));
        assert_eq!(ops.errors.get("test-dropped-upload"), None);
    }

    /// A directory opens but can't be read, like a file that fails mid-upload.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_upload_whose_file_fails_to_read_is_the_file_s_failure() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let accepted = attempts.clone();
        tokio::spawn(async move {
            let mut open = Vec::new();
            while let Ok((connection, _)) = listener.accept().await {
                accepted.fetch_add(1, Ordering::Relaxed);
                open.push(connection);
            }
        });
        let builder = AmazonS3Builder::new()
            .with_access_key_id("fixture")
            .with_secret_access_key("fixture")
            .with_region("us-east-1")
            .with_bucket_name("grad")
            .with_allow_http(true)
            .with_endpoint(format!("http://{addr}"));
        let builder = direct(builder);
        let objects = Objects::s3(builder, None).unwrap();
        let Objects::S3(clients) = &objects else {
            unreachable!()
        };
        let unreadable = tempfile::tempdir().unwrap();
        let path = Objects::path("artifacts/ws/a").unwrap();
        let upload = objects.put_file_s3_single(clients, path, unreadable.path(), 5, [0; 32]);
        // Retried like any failed attempt, then ended as the file's failure,
        // after it had reached the store: timed, not counted.
        let result = tokio::time::timeout(std::time::Duration::from_secs(30), upload)
            .await
            .unwrap();
        assert!(matches!(result, Err(Failure::Reached(_))));
        // A read error is retried, as before this was counted. The last
        // connection can still be waiting to be accepted.
        let all = async {
            while attempts.load(Ordering::Relaxed) < 6 {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        };
        let arrived = tokio::time::timeout(std::time::Duration::from_secs(5), all).await;
        let seen = attempts.load(Ordering::Relaxed);
        assert!(arrived.is_ok(), "saw {seen} of 6 attempts");
        // Long enough for a seventh, wrongly made attempt to be accepted too.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert_eq!(attempts.load(Ordering::Relaxed), 6);
    }

    #[tokio::test]
    async fn only_writes_initialize_missing_local_storage() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("storage");
        let objects = Objects::local(root.clone());

        assert!(matches!(
            objects.delete("ws/file").await,
            Err(StoreError::NotFound)
        ));
        assert!(matches!(
            objects.head("ws/file").await,
            Err(StoreError::NotFound)
        ));
        assert!(objects.list(&["ws"]).unwrap().next().await.is_none());
        assert!(!root.exists());

        objects.put("ws/file", vec![1]).await.unwrap();
        assert_eq!(objects.head("ws/file").await.unwrap(), 1);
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
        let builder = direct(builder);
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
