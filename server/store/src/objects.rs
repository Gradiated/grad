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
pub use upload::SignedUpload;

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
    region: String,
    internal: Arc<AmazonS3>,
    public: Arc<AmazonS3>,
    http: reqwest::Client,
    /// object_store's per-request timeout, unless disabled.
    timeout: Option<std::time::Duration>,
}
impl S3Clients {
    fn new(builder: AmazonS3Builder, public_endpoint: Option<String>) -> Result<Self, StoreError> {
        // A timed-out read tells whose time it was by its request's deadline,
        // which the client marks on the request's errors.
        let builder = builder.with_http_connector(Noting::default());
        let region = builder
            .get_config_value(&object_store::aws::AmazonS3ConfigKey::Region)
            .unwrap_or_else(|| "us-east-1".to_owned());
        let http = build_http_client(&builder)?;
        // object_store's default client options carry a 30 s timeout, so
        // there's a value here unless it was disabled.
        let timeout = builder
            .get_config_value(&object_store::aws::AmazonS3ConfigKey::Client(
                object_store::ClientConfigKey::Timeout,
            ))
            .and_then(|value| humantime::parse_duration(&value).ok());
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
            timeout,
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
    !matches!(e, StoreError::NotFound) || op == PUT || op == LIST_OLDER
}

/// Why an observed call failed. A local file the call reads (`Local`) is not
/// the store, so only `Store` failures count.
enum Failure {
    Store(StoreError),
    Local(StoreError),
    /// A missing bucket answers 404 like a missing key. Callers still see
    /// NotFound, with nothing about the bucket, but it counts.
    NoBucket,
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
    /// The caller's error for `op`. A missing bucket is NotFound where a key
    /// can be missing, as on a read, and Storage on a write (put, copy,
    /// delete), which a missing bucket fails, so callers answer it as a
    /// failure, not a missing resource.
    fn for_caller(self, op: &str) -> StoreError {
        match self {
            Self::NoBucket if [PUT, "copy", "delete"].contains(&op) => StoreError::Storage,
            failure => failure.into_error(),
        }
    }
    fn into_error(self) -> StoreError {
        match self {
            Self::Store(e) | Self::Local(e) | Self::Unopened(e) | Self::Reached(e) => e,
            Self::NoBucket => StoreError::NotFound,
        }
    }
}

/// S3 names a missing bucket in the 404's body, which object_store keeps.
/// A HEAD has no body, so its missing bucket looks like a missing key.
fn no_bucket(e: &object_store::Error) -> bool {
    matches!(e, object_store::Error::NotFound { source, .. }
        if source.to_string().contains("<Code>NoSuchBucket</Code>"))
}

/// The store's error in an observed call.
fn failure(e: object_store::Error) -> Failure {
    if no_bucket(&e) {
        Failure::NoBucket
    } else {
        Failure::Store(err(e))
    }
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
        Err(Failure::NoBucket) => timer.failed = true,
        Err(Failure::Local(_)) => timer.local = true,
        Err(Failure::Unopened(_)) => {
            timer.local = true;
            crate::metrics::count_storage_error(op);
        }
        Err(Failure::Reached(_)) => (),
    }
    result.map_err(|failure| failure.for_caller(op))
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
            Poll::Ready(Some(Err(Failure::NoBucket))) => true,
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

/// An object's bytes after getStream opened it. A read error counts as a
/// failed getStream, unless the client cut the request short for the reader.
/// The store client's request timeout runs over the whole request, the
/// reader's time away included, so a timeout counts as cancelled if the
/// reader was away for most of the timeout before the request's deadline, as
/// does any error after the reader stayed away longer than the timeout, and a
/// stream dropped after its first read and before its last byte. A deleted
/// object is an answer, a missing bucket isn't.
struct Body {
    op: &'static str,
    bytes: BoxStream<'static, object_store::Result<bytes::Bytes>>,
    /// Bytes still to come. A reader that knows the size, like a response
    /// with a Content-Length, can stop at the last byte without asking for
    /// the end.
    left: u64,
    /// The reader's time away over the store client's request timeout, if
    /// it has one.
    absence: Option<Absence>,
    /// When the reader last got bytes, or the object opened.
    handed: Instant,
    /// The reader's current read has begun.
    reading: bool,
    /// The reader stayed away longer than the request timeout before its
    /// current read.
    stalled: bool,
    /// The reader asked for bytes. One that never did, like a HEAD
    /// response, didn't wait on the read.
    asked: bool,
    /// The stream failed, delivered its last byte or ended. A 0-byte
    /// object settles when its stream ends.
    settled: bool,
}

impl Body {
    fn new(
        op: &'static str,
        bytes: BoxStream<'static, object_store::Result<bytes::Bytes>>,
        size: u64,
        timeout: Option<std::time::Duration>,
    ) -> Self {
        Self {
            op,
            bytes,
            left: size,
            absence: timeout.map(Absence::new),
            handed: Instant::now(),
            reading: false,
            stalled: false,
            asked: false,
            settled: false,
        }
    }
}

impl Stream for Body {
    type Item = object_store::Result<bytes::Bytes>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        this.asked = true;
        if !this.reading {
            this.reading = true;
            let now = Instant::now();
            let away = now - this.handed;
            this.stalled = this.absence.as_ref().is_some_and(|a| away > a.window);
            if let Some(absence) = &mut this.absence {
                absence.add(this.handed, now);
            }
        }
        let poll = this.bytes.poll_next_unpin(cx);
        match &poll {
            Poll::Ready(Some(Ok(bytes))) => {
                (this.handed, this.reading) = (Instant::now(), false);
                this.left = this.left.saturating_sub(bytes.len() as u64);
                this.settled |= this.left == 0;
            }
            Poll::Ready(Some(Err(e))) if !this.settled => {
                this.settled = true;
                let deleted = matches!(e, object_store::Error::NotFound { .. }) && !no_bucket(e);
                // The reader's pace ran the request out of time: it was away
                // for most of the timeout before the deadline of the request
                // that timed out. A timeout before that deadline, like on
                // connecting, isn't the reader's.
                let paced = timed_out(e)
                    && (this.absence.as_ref().zip(began(e))).is_some_and(|(a, began)| {
                        let deadline = began + a.window;
                        deadline <= Instant::now() && a.within(deadline) > a.window / 2
                    });
                if !deleted {
                    if this.stalled || paced {
                        crate::metrics::cancel_storage(this.op);
                    } else {
                        crate::metrics::count_storage_error(this.op);
                    }
                }
            }
            Poll::Ready(None) => {
                // Short of the object's size: the store gave too few bytes.
                if !this.settled && this.left > 0 {
                    crate::metrics::count_storage_error(this.op);
                }
                this.settled = true;
            }
            _ => (),
        }
        poll
    }
}

impl Drop for Body {
    fn drop(&mut self) {
        if self.asked && !self.settled {
            crate::metrics::cancel_storage(self.op);
        }
    }
}

/// object_store's own HTTP client, marking each request's errors with when
/// the request began, so a read that times out knows the deadline of the
/// request that did. A credential request is made while its reader waits,
/// so the timeout before its deadline holds none of the reader's absence.
#[derive(Debug, Default)]
struct Noting(object_store::client::ReqwestConnector);

impl object_store::client::HttpConnector for Noting {
    fn connect(
        &self,
        options: &object_store::ClientOptions,
    ) -> object_store::Result<object_store::client::HttpClient> {
        let client = self.0.connect(options)?;
        Ok(object_store::client::HttpClient::new(Noted(client)))
    }
}

#[derive(Debug)]
struct Noted(object_store::client::HttpClient);

impl object_store::client::HttpService for Noted {
    // The trait is an async_trait one, spelled out.
    fn call<'life0, 'async_trait>(
        &'life0 self,
        req: object_store::client::HttpRequest,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<
                        object_store::client::HttpResponse,
                        object_store::client::HttpError,
                    >,
                > + Send
                + 'async_trait,
        >,
    >
    where
        'life0: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let began = Instant::now();
            match self.0.execute(req).await {
                Ok(resp) => Ok(resp.map(|body| {
                    object_store::client::HttpResponseBody::new(Marked { body, began })
                })),
                Err(e) => Err(Started::mark(e, began)),
            }
        })
    }
}

/// A store request's error, with when the request began. It stands in for
/// the HttpError's direct source, so the chain reads as it did unmarked.
/// That holds for its messages, not for that one source's type: a downcast
/// at that level (to the reqwest or io error there) finds nothing, while its
/// own causes still downcast normally. As of object_store 0.12.5 nothing
/// there downcasts past the HttpError, whose kind is kept. `described`
/// reads that hidden source, and the kind, from the `Started` itself.
#[derive(Debug)]
struct Started {
    at: Instant,
    error: object_store::client::HttpError,
}

impl Started {
    fn mark(
        error: object_store::client::HttpError,
        at: Instant,
    ) -> object_store::client::HttpError {
        object_store::client::HttpError::new(error.kind(), Self { at, error })
    }
}

impl std::fmt::Display for Started {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // An HttpError always has a source (`HttpError::new` takes one).
        match std::error::Error::source(&self.error) {
            Some(source) => write!(f, "{source}"),
            None => Ok(()),
        }
    }
}

impl std::error::Error for Started {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        std::error::Error::source(&self.error).and_then(std::error::Error::source)
    }
}

/// A response's body, marking its errors with when its request began.
struct Marked {
    body: object_store::client::HttpResponseBody,
    began: Instant,
}

impl http_body::Body for Marked {
    type Data = bytes::Bytes;
    type Error = object_store::client::HttpError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        let began = this.began;
        let frame = Pin::new(&mut this.body).poll_frame(cx);
        frame.map(|frame| frame.map(|frame| frame.map_err(|e| Started::mark(e, began))))
    }
    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }
    fn size_hint(&self) -> http_body::SizeHint {
        self.body.size_hint()
    }
}

/// When the request that an error ended began, if the error says.
fn began(e: &object_store::Error) -> Option<Instant> {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(e);
    while let Some(e) = source {
        if let Some(started) = e.downcast_ref::<Started>() {
            return Some(started.at);
        }
        source = e.source();
    }
    None
}

/// A store error for a log. A `remote` store's error text can echo what a
/// request carried, so only typed facts from its chain and object_store's
/// own fixed wording are given: its variant, the step that failed, how a
/// failed request went (method, time, retries, HTTP status and S3 code) and
/// the kinds of HTTP and io errors in it. A local error is whole.
fn described(e: &(dyn std::error::Error + 'static), remote: bool) -> String {
    use object_store::client::HttpError;
    if !remote {
        return e.to_string();
    }
    let mut facts = Vec::new();
    if let Some(e) = e.downcast_ref::<object_store::Error>() {
        facts.push(variant(e));
    }
    let io = |e: &(dyn std::error::Error + 'static)| {
        let io = e.downcast_ref::<std::io::Error>();
        io.map(|io| format!("io {:?}", io.kind()))
    };
    let mut source = Some(e);
    while let Some(err) = source {
        // Read, never logged.
        let text = err.to_string();
        facts.extend(step_of(&text));
        facts.extend(request_of(&text));
        if let Some(status) = status_of(&text) {
            facts.push(format!("HTTP {status}"));
            facts.extend(s3_code(&text).map(|code| format!("code {code}")));
        } else if text.starts_with("Server returned error response") {
            facts.push("error response".to_owned());
            facts.extend(s3_code(&text).map(|code| format!("code {code}")));
        }
        if let Some(http) = err.downcast_ref::<HttpError>() {
            facts.push(format!("{:?}", http.kind()).to_lowercase());
        }
        // A marked request's HttpError hides behind its mark, whatever wraps
        // it: object_store's request error is transparent to it.
        if let Some(started) = err.downcast_ref::<Started>() {
            facts.push(format!("{:?}", started.error.kind()).to_lowercase());
            facts.extend(std::error::Error::source(&started.error).and_then(io));
        }
        facts.extend(io(err));
        source = err.source();
    }
    let mut seen = std::collections::HashSet::new();
    facts.retain(|fact| seen.insert(fact.clone()));
    match facts.is_empty() {
        true => "an unknown error".to_owned(),
        false => facts.join(", "),
    }
}

/// The step an object_store S3 client error names, in its own fixed wording
/// ("Error performing complete multipart request", "Got invalid multipart
/// response"; aws/client.rs): letters and spaces only.
fn step_of(text: &str) -> Option<String> {
    let head = text.split(": ").next()?;
    let fixed = ["Error performing ", "Error getting ", "Got invalid "];
    let named = fixed.iter().any(|prefix| head.starts_with(prefix));
    let plain = head.chars().all(|c| c.is_ascii_alphabetic() || c == ' ');
    (named && plain).then(|| head.to_lowercase())
}

/// How a failed request went, from object_store's own fixed start to its
/// message ("Error performing PUT {uri} in 1.2s, after 3 retries, ..."; the
/// uri is ours): its method, time and retries.
fn request_of(text: &str) -> Vec<String> {
    let request = || {
        let rest = text.strip_prefix("Error performing ")?;
        let (method, rest) = rest.split_once(' ')?;
        ["GET", "PUT", "POST", "DELETE", "HEAD"]
            .contains(&method)
            .then_some(())?;
        let head = rest.split(" - ").next()?;
        let after = head.split_once(" in ")?.1;
        let took = after.split(',').next()?.trim();
        let timed = took
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | 'µ'));
        let mut facts = vec![match timed && !took.is_empty() {
            true => format!("{method} in {took}"),
            false => method.to_owned(),
        }];
        let retries = after
            .split(", after ")
            .nth(1)
            .and_then(|r| r.split(' ').next());
        if let Some(retries) = retries.and_then(|r| r.parse::<u32>().ok()) {
            facts.push(format!("after {retries} retries"));
        }
        Some(facts)
    };
    request().unwrap_or_default()
}

/// An object_store error's variant, in words.
fn variant(e: &object_store::Error) -> String {
    use object_store::Error;
    let named = match e {
        Error::Generic { store, .. } => return format!("{store} error"),
        Error::NotFound { .. } => "not found",
        Error::AlreadyExists { .. } => "already exists",
        Error::Precondition { .. } => "precondition failed",
        Error::NotModified { .. } => "not modified",
        Error::PermissionDenied { .. } => "permission denied",
        Error::Unauthenticated { .. } => "unauthenticated",
        Error::NotImplemented => "not implemented",
        Error::NotSupported { .. } => "not supported",
        Error::InvalidPath { .. } => "invalid path",
        _ => "store error",
    };
    named.to_owned()
}

/// The HTTP status a failed request's error starts with, rebuilt from its
/// number.
fn status_of(text: &str) -> Option<http::StatusCode> {
    let rest = text.strip_prefix("Server returned non-2xx status code: ")?;
    http::StatusCode::from_bytes(rest.get(..3)?.as_bytes()).ok()
}

/// The S3 error code in a response body, if it has one: the code if it's on
/// S3's documented list (Amazon S3 User Guide, "List of error codes"), a code
/// this module names, or a MinIO code ("XMinio..."), else "other". A code is
/// the store's text, so nothing else is repeated: a secret echoed into one,
/// whatever it looks like, isn't.
fn s3_code(body: &str) -> Option<&str> {
    const KNOWN: &[&str] = &[
        "AccessControlListNotSupported",
        "AccessDenied",
        "AccessPointAlreadyOwnedByYou",
        "AccountProblem",
        "AllAccessDisabled",
        "AmbiguousGrantByEmailAddress",
        "AuthorizationHeaderMalformed",
        "AuthorizationQueryParametersError",
        "BadDigest",
        "BucketAlreadyExists",
        "BucketAlreadyOwnedByYou",
        "BucketHasAccessPointsAttached",
        "BucketNotEmpty",
        "ClientTokenConflict",
        "ConditionalRequestConflict",
        "ConnectionClosedByRequester",
        "CredentialsNotSupported",
        "CrossLocationLoggingProhibited",
        "DeviceNotActiveError",
        "EndpointNotFound",
        "EntityTooLarge",
        "EntityTooSmall",
        "ExpiredToken",
        "IllegalLocationConstraintException",
        "IllegalVersioningConfigurationException",
        "IncompleteBody",
        "IncorrectEndpoint",
        "IncorrectNumberOfFilesInPostRequest",
        "InlineDataTooLarge",
        "InternalError",
        "InvalidAccessKeyId",
        "InvalidAccessPoint",
        "InvalidAccessPointAliasError",
        "InvalidAddressingHeader",
        "InvalidArgument",
        "InvalidBucketAclWithObjectOwnership",
        "InvalidBucketName",
        "InvalidBucketOwnerAWSAccountID",
        "InvalidBucketState",
        "InvalidDigest",
        "InvalidEncryptionAlgorithmError",
        "InvalidHostHeader",
        "InvalidHttpMethod",
        "InvalidLocationConstraint",
        "InvalidObjectState",
        "InvalidPart",
        "InvalidPartOrder",
        "InvalidPayer",
        "InvalidPolicyDocument",
        "InvalidRequest",
        "InvalidSecurity",
        "InvalidSessionException",
        "InvalidSignature",
        "InvalidStorageClass",
        "InvalidTag",
        "InvalidTargetBucketForLogging",
        "InvalidToken",
        "InvalidURI",
        "KeyTooLongError",
        "MalformedACLError",
        "MalformedPOSTRequest",
        "MalformedPolicy",
        "MalformedXML",
        "MaxMessageLengthExceeded",
        "MaxPostPreDataLengthExceededError",
        "MetadataTooLarge",
        "MethodNotAllowed",
        "MissingAuthenticationToken",
        "MissingContentLength",
        "MissingRequestBodyError",
        "MissingSecurityHeader",
        "NoLoggingStatusForKey",
        "NoSuchAccessPoint",
        "NoSuchAsyncRequest",
        "NoSuchBucket",
        "NoSuchBucketPolicy",
        "NoSuchCORSConfiguration",
        "NoSuchKey",
        "NoSuchLifecycleConfiguration",
        "NoSuchMultiRegionAccessPoint",
        "NoSuchObjectLockConfiguration",
        "NoSuchPart",
        "NoSuchTagSet",
        "NoSuchUpload",
        "NoSuchVersion",
        "NoSuchWebsiteConfiguration",
        "NoTransformationDefined",
        "NotDeviceOwnerError",
        "NotImplemented",
        "NotModified",
        "NotSignedUp",
        "ObjectLockConfigurationNotFoundError",
        "OperationAborted",
        "OwnershipControlsNotFoundError",
        "PermanentRedirect",
        "PermanentRedirectControlError",
        "PreconditionFailed",
        "Redirect",
        "RequestHeaderSectionTooLarge",
        "RequestIsNotMultiPartContent",
        "RequestTimeTooSkewed",
        "RequestTimeout",
        "RequestTorrentOfBucketError",
        "ResponseInterrupted",
        "RestoreAlreadyInProgress",
        "ServerSideEncryptionConfigurationNotFoundError",
        "ServiceUnavailable",
        "SignatureDoesNotMatch",
        "SlowDown",
        "TagPolicyException",
        "TemporaryRedirect",
        "TokenCodeInvalidError",
        "TokenRefreshRequired",
        "TooManyAccessPoints",
        "TooManyBuckets",
        "TooManyMultiRegionAccessPointregionsError",
        "TooManyMultiRegionAccessPoints",
        "UnauthorizedAccessError",
        "UnexpectedContent",
        "UnexpectedIPError",
        "UnresolvableGrantByEmailAddress",
        "UnsupportedArgument",
        "UnsupportedSignature",
        "UserKeyMustBeSpecified",
        "XAmzContentChecksumMismatch",
        "XAmzContentSHA256Mismatch",
    ];
    let start = body.find("<Code>")? + "<Code>".len();
    let code = &body[start..];
    let code = &code[..code.find("</Code>")?];
    let minio = code.strip_prefix("XMinio").is_some_and(|rest| {
        (1..=58).contains(&rest.len()) && rest.chars().all(|c| c.is_ascii_alphanumeric())
    });
    Some(match KNOWN.contains(&code) || minio {
        true => code,
        false => "other",
    })
}

/// Whether the store client's request timeout ended a request.
fn timed_out(e: &object_store::Error) -> bool {
    use object_store::client::{HttpError, HttpErrorKind};
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(e);
    while let Some(e) = source {
        let kind = e.downcast_ref::<HttpError>().map(HttpError::kind);
        if kind == Some(HttpErrorKind::Timeout) {
            return true;
        }
        source = e.source();
    }
    false
}

/// A reader's time away from a stream with a request timeout, kept in slots
/// of 1/32 of the timeout, two timeouts back, so the timeout before a
/// deadline that has already passed can still be read.
struct Absence {
    window: std::time::Duration,
    since: Instant,
    /// The slot number and nanoseconds away in it, at the slot number
    /// modulo `KEPT`.
    slots: [(u64, u64); Absence::KEPT],
}

impl Absence {
    /// Slots in one timeout.
    const SLOTS: u128 = 32;
    const KEPT: usize = 2 * Self::SLOTS as usize;

    fn new(window: std::time::Duration) -> Self {
        Self {
            window,
            since: Instant::now(),
            slots: [(0, 0); Self::KEPT],
        }
    }

    fn width(&self) -> u128 {
        (self.window.as_nanos() / Self::SLOTS).max(1)
    }

    fn nanos(&self, at: Instant) -> u128 {
        at.saturating_duration_since(self.since).as_nanos()
    }

    /// Notes the reader away from `from` until `to`.
    fn add(&mut self, from: Instant, to: Instant) {
        let width = self.width();
        let end = self.nanos(to);
        // Time before the slots kept can't matter.
        let kept = width * Self::KEPT as u128;
        let mut at = self.nanos(from).max(end.saturating_sub(kept));
        while at < end {
            let slot = at / width;
            let next = ((slot + 1) * width).min(end);
            let entry = &mut self.slots[(slot % Self::KEPT as u128) as usize];
            if u128::from(entry.0) != slot {
                *entry = (slot as u64, 0);
            }
            entry.1 += (next - at) as u64;
            at = next;
        }
    }

    /// The time away over the timeout up to `at`, to within a slot.
    fn within(&self, at: Instant) -> std::time::Duration {
        let last = self.nanos(at) / self.width();
        let away = (self.slots.iter())
            .filter(|(slot, _)| {
                let slot = u128::from(*slot);
                slot <= last && slot + Self::SLOTS > last
            })
            .map(|(_, nanos)| nanos)
            .sum();
        std::time::Duration::from_nanos(away)
    }
}

/// Failures last logged, by the storage directory that has one going on.
type Failures = std::sync::Mutex<std::collections::BTreeMap<PathBuf, String>>;
static OPEN_FAILED: Failures = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Notes the state of `dir`'s failure, logged once while it lasts, `None`
/// once it ends. Whether this one is news, and so worth logging.
fn news(failures: &Failures, dir: &std::path::Path, now: Option<String>) -> bool {
    let mut failures = failures
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match now {
        Some(now) => {
            // Bounded: a directory dropped from it only logs its failure again.
            if failures.len() >= 64 && !failures.contains_key(dir) {
                failures.pop_first();
            }
            failures.insert(dir.to_owned(), now.clone()) != Some(now)
        }
        None => {
            failures.remove(dir);
            false
        }
    }
}

impl Objects {
    pub fn local(root: PathBuf) -> Self {
        Self::Local(root)
    }
    /// An S3 bucket; `public_endpoint` signs the links clients follow. The
    /// store's requests go through object_store's own HTTP client, wrapped to
    /// time them, so an HTTP connector set on `builder` isn't kept.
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
        self.client().map_err(Failure::Unopened)
    }
    /// Only this module calls the bucket, so every call is observed.
    fn client(&self) -> Result<Arc<dyn ObjectStore>, StoreError> {
        match self {
            Self::S3(s) => Ok(s.internal.clone()),
            Self::Local(dir) => {
                // The caller gets a bare error, so its cause is logged: once
                // while the same failure lasts, since every op opens it.
                let failed = |error: &dyn std::fmt::Display| {
                    let shown = dir.display();
                    let message = format!("Opening storage directory {shown} failed: {error}");
                    if news(&OPEN_FAILED, dir, Some(message.clone())) {
                        report!("{message}");
                    }
                    StoreError::Storage
                };
                std::fs::create_dir_all(dir).map_err(|e| failed(&e))?;
                let store = object_store::local::LocalFileSystem::new_with_prefix(dir);
                let store = store.map_err(|e| failed(&e))?;
                // Open again, so the next failure is news.
                news(&OPEN_FAILED, dir, None);
                Ok(Arc::new(store))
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
            .inspect_err(|_| crate::metrics::count_storage_error(LIST_OLDER))?;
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
        let path = Self::path(key)?;
        observe("get", async {
            let object = self.open()?.get(&path).await.map_err(failure)?;
            Ok(object.bytes().await.map_err(failure)?.to_vec())
        })
        .await
    }
    pub async fn put(&self, key: &str, data: Vec<u8>) -> Result<(), StoreError> {
        let path = Self::path(key)?;
        observe(PUT, async {
            self.open()?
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
            self.open()?.delete(&path).await.map_err(failure)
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
        self.body("getStream", key).await
    }
    /// An object's bytes, with `op` timed until the object opens, as in the
    /// TypeScript server. Body counts how the read after it ends.
    async fn body(&self, op: &'static str, key: &str) -> Result<Body, StoreError> {
        let path = Self::path(key)?;
        let open = async { self.open()?.get(&path).await.map_err(failure) };
        let opened = observe(op, open).await?;
        let size = opened.range.end - opened.range.start;
        let timeout = match self {
            Self::S3(clients) => clients.timeout,
            Self::Local(_) => None,
        };
        let bytes = opened.into_stream();
        Ok(Body::new(op, bytes, size, timeout))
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
    /// missing bucket's too, and its caller gets Storage, as from any put:
    /// publishing a training artifact fails its run on that.
    async fn put_file_multipart(&self, path: Path, file: &std::path::Path) -> Result<(), Failure> {
        use tokio::io::AsyncReadExt;
        // The caller gets a bare error, so its cause is logged.
        let key = path.to_string();
        let opened = tokio::fs::File::open(file).await;
        let mut reader = opened.map_err(|e| {
            let path = file.display();
            report!("Multipart PUT {key}: opening {path} failed: {e}");
            Failure::local(e)
        })?;
        let store = self.open()?;
        let remote = matches!(self, Self::S3(_));
        let failed = |error: &(dyn std::error::Error + 'static)| {
            report!("Multipart PUT {key} failed: {}", described(error, remote));
            StoreError::Storage
        };
        let mut writer =
            object_store::buffered::BufWriter::with_capacity(store, path, MULTIPART_AFTER);
        let mut buf = vec![0; 1024 * 1024];
        let mut written = 0;
        loop {
            let read = reader.read(&mut buf).await;
            let count = read.map_err(|e| {
                let path = file.display();
                report!("Multipart PUT {key}: reading {path} failed: {e}");
                read_failed(written, e)
            })?;
            if count == 0 {
                break;
            }
            written += count;
            writer
                .put(bytes::Bytes::copy_from_slice(&buf[..count]))
                .await
                .map_err(|e| failed(&e))?;
        }
        // Shutting the writer down completes the upload in the store.
        // The writer's io::Error wraps the store's.
        tokio::io::AsyncWriteExt::shutdown(&mut writer)
            .await
            .map_err(|e| match e.get_ref() {
                Some(store) => failed(store),
                None => failed(&e),
            })?;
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
            let handle = tokio::fs::File::open(file).await.map_err(|e| {
                let path = file.display();
                report!("S3 PUT {key}: opening {path} failed: {e}");
                blame(true, store_failed, reached)
            })?;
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
                        let code = s3_code(&body).map(|code| format!(", code {code}"));
                        let code = code.unwrap_or_default();
                        report!("S3 PUT {key}: reading {path} failed: {cause} ({status}{code})");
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
                    let code = s3_code(&body).map(|code| format!(", code {code}"));
                    let code = code.unwrap_or_default();
                    report!("S3 PUT {key} failed ({status}{code})");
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
        assert!(no_bucket(&gone("<Error><Code>NoSuchBucket</Code></Error>")));
        assert!(!no_bucket(&gone("<Error><Code>NoSuchKey</Code></Error>")));
        let missing = observe::<()>("test-no-bucket", async { Err(Failure::NoBucket) });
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

    #[tokio::test]
    async fn a_timed_out_read_is_blamed_on_whoever_held_the_request() {
        use object_store::{aws::AmazonS3ConfigKey, ClientConfigKey};
        use std::time::Duration;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        // A store that sends an object's first byte, 2.8 s late for
        // ws/slow, and never the rest. For ws/reset it closes the connection
        // after 2 s, and answers the range retry with two more bytes, 1.4 s
        // apart. Times are against a 4 s request timeout.
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let (mut got, mut buf) = (Vec::new(), [0; 4096]);
                    while !got.windows(4).any(|w| w == b"\r\n\r\n") {
                        match socket.read(&mut buf).await {
                            Ok(0) | Err(_) => return,
                            Ok(read) => got.extend_from_slice(&buf[..read]),
                        }
                    }
                    let got = String::from_utf8_lossy(&got).to_ascii_lowercase();
                    let modified = "ETag: \"e\"\r\nLast-Modified: Tue, 22 Dec 2026 00:00:00 GMT";
                    if got.contains("\r\nrange:") {
                        let head = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: 9\r\n\
                            Content-Range: bytes 1-9/10\r\n{modified}\r\n\r\ny"
                        );
                        let _ = socket.write_all(head.as_bytes()).await;
                        tokio::time::sleep(Duration::from_millis(1400)).await;
                        let _ = socket.write_all(b"z").await;
                        std::future::pending::<()>().await;
                    }
                    let head =
                        format!("HTTP/1.1 200 OK\r\nContent-Length: 10\r\n{modified}\r\n\r\n");
                    let _ = socket.write_all(head.as_bytes()).await;
                    if got.contains("/slow ") {
                        tokio::time::sleep(Duration::from_millis(2800)).await;
                    }
                    let _ = socket.write_all(b"x").await;
                    if got.contains("/reset ") {
                        tokio::time::sleep(Duration::from_millis(2000)).await;
                        return;
                    }
                    std::future::pending::<()>().await;
                });
            }
        });
        let builder = AmazonS3Builder::new()
            .with_access_key_id("fixture")
            .with_secret_access_key("fixture")
            .with_region("us-east-1")
            .with_bucket_name("grad")
            .with_allow_http(true)
            .with_endpoint(format!("http://{addr}"))
            .with_config(AmazonS3ConfigKey::Client(ClientConfigKey::Timeout), "4s");
        let client = |max_retries, unsigned| {
            let retry = object_store::RetryConfig {
                max_retries,
                ..Default::default()
            };
            let builder = builder.clone().with_retry(retry);
            Objects::s3(direct(builder.with_skip_signature(unsigned)), None).unwrap()
        };
        // Retrying signs its requests; unsigned doesn't, as with
        // AWS_SKIP_SIGNATURE.
        let (objects, retrying, unsigned) = (client(0, false), client(1, false), client(0, true));
        let read = |op, key| {
            let objects = &objects;
            async move { objects.body(op, key).await.unwrap() }
        };
        let outcome = |op: &str| {
            let ops = crate::metrics::storage_ops();
            let n =
                |m: &std::collections::BTreeMap<&'static str, u64>| m.get(op).copied().unwrap_or(0);
            (n(&ops.errors), n(&ops.cancelled))
        };
        // The reader waited on the store until the timeout: the store's failure.
        let mut waited = read("test-timeout-waited", "ws/a").await;
        assert!(waited.next().await.unwrap().is_ok());
        assert!(waited.next().await.unwrap().is_err());
        assert_eq!(outcome("test-timeout-waited"), (1, 0));
        // The reader was away for most of it: cancelled. Its requests are
        // unsigned, which are timed too; the retry below signs its own.
        let mut away = unsigned.body("test-timeout-away", "ws/a").await.unwrap();
        assert!(away.next().await.unwrap().is_ok());
        tokio::time::sleep(Duration::from_millis(2800)).await;
        assert!(away.next().await.unwrap().is_err());
        assert_eq!(outcome("test-timeout-away"), (0, 1));
        // The store held most of it, and the deadline passed once the reader
        // had left: the store's failure, though the reader saw it 2 s late.
        let mut slow = read("test-timeout-slow", "ws/slow").await;
        assert!(slow.next().await.unwrap().is_ok());
        tokio::time::sleep(Duration::from_millis(3200)).await;
        assert!(slow.next().await.unwrap().is_err());
        assert_eq!(outcome("test-timeout-slow"), (1, 0));
        // A read cut off by the store goes on, on object_store's retry, a
        // new request with its own deadline. That one passed while the
        // reader was away for most of the retry's timeout: cancelled, though
        // the first request's deadline came early in the absence.
        let mut reset = retrying
            .body("test-timeout-reset", "ws/reset")
            .await
            .unwrap();
        // All three bytes, however the client splits them.
        let mut got = Vec::new();
        while got.len() < 3 {
            got.extend_from_slice(&reset.next().await.unwrap().unwrap());
        }
        assert_eq!(got, b"xyz");
        tokio::time::sleep(Duration::from_millis(3500)).await;
        assert!(reset.next().await.unwrap().is_err());
        assert_eq!(outcome("test-timeout-reset"), (0, 1));
    }

    #[test]
    fn a_request_s_errors_say_when_it_began() {
        use object_store::client::{HttpError, HttpErrorKind};
        // The mark rides on the error the request ended with, however
        // object_store wraps it, and keeps its kind and message.
        let at = Instant::now() - std::time::Duration::from_secs(5);
        // A cause with a cause of its own, so the chain has three levels.
        #[derive(Debug)]
        struct Cause(std::io::Error);
        impl std::fmt::Display for Cause {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("request failed")
            }
        }
        impl std::error::Error for Cause {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.0)
            }
        }
        let timed_out = || {
            let cause = Cause(std::io::Error::other("connection reset"));
            HttpError::new(HttpErrorKind::Timeout, cause)
        };
        let marked = Started::mark(timed_out(), at);
        assert_eq!(marked.kind(), HttpErrorKind::Timeout);
        // Its whole chain reads as the unmarked error's does.
        let chain = |e: &dyn std::error::Error| {
            let mut chain = vec![e.to_string()];
            let mut source = e.source();
            while let Some(e) = source {
                chain.push(e.to_string());
                source = e.source();
            }
            chain
        };
        let unmarked = chain(&timed_out());
        assert_eq!(unmarked.len(), 3);
        assert_eq!(chain(&marked), unmarked);
        let wrapped = object_store::Error::Generic {
            store: "S3",
            source: Box::new(marked),
        };
        assert_eq!(began(&wrapped), Some(at));
        assert_eq!(began(&object_store::Error::NotImplemented), None);
    }

    #[test]
    fn an_absence_sums_the_last_window() {
        use std::time::Duration;
        let mut absence = Absence::new(Duration::from_secs(32));
        let since = absence.since;
        let at = |secs| since + Duration::from_secs(secs);
        absence.add(at(0), at(10));
        assert_eq!(absence.within(at(10)), Duration::from_secs(10));
        assert_eq!(absence.within(at(50)), Duration::ZERO);
        // A long absence fills the window, to within a slot.
        absence.add(at(60), at(200));
        let away = absence.within(at(200));
        assert!(away >= Duration::from_secs(31) && away <= Duration::from_secs(32));
        // A timeout back can still be read.
        let away = absence.within(at(180));
        assert!(away >= Duration::from_secs(31) && away <= Duration::from_secs(32));
    }

    /// A request made while the reader waits, like a retry or a credential
    /// fetch, times out on a window of the reader's wait: the store's.
    #[tokio::test]
    async fn a_request_made_while_the_reader_waits_times_out_on_the_store() {
        use std::time::Duration;
        let window = Duration::from_secs(1);
        let bytes = futures_util::stream::iter([0, 1])
            .then(|n| async move {
                if n == 0 {
                    return Ok(bytes::Bytes::from_static(b"x"));
                }
                let began = Instant::now();
                tokio::time::sleep(Duration::from_millis(1300)).await;
                let e = object_store::client::HttpError::new(
                    object_store::client::HttpErrorKind::Timeout,
                    std::io::Error::other("timed out"),
                );
                let source = Box::new(Started::mark(e, began));
                Err(object_store::Error::Generic {
                    store: "S3",
                    source,
                })
            })
            .boxed();
        let mut body = Body::new("test-read-requested", bytes, 2, Some(window));
        assert!(body.next().await.unwrap().is_ok());
        // Away for more than half a timeout, but before the request began.
        // Set, not slept, so the read starts at once: only the request's own
        // wait is real, and running late there changes nothing.
        body.absence.as_mut().unwrap().since -= Duration::from_secs(5);
        body.handed -= Duration::from_millis(600);
        assert!(body.next().await.unwrap().is_err());
        let errors = crate::metrics::storage_ops().errors;
        assert_eq!(errors.get("test-read-requested"), Some(&1));
    }

    #[tokio::test]
    async fn a_read_after_open_counts_how_it_ends() {
        use std::time::Duration;
        let outcome = |op: &str| {
            let ops = crate::metrics::storage_ops();
            let n =
                |m: &std::collections::BTreeMap<&'static str, u64>| m.get(op).copied().unwrap_or(0);
            (n(&ops.errors), n(&ops.cancelled))
        };
        let thirty = Some(Duration::from_secs(30));
        let failing = || {
            let chunks = [
                Ok(bytes::Bytes::from_static(b"x")),
                Err(object_store::Error::NotImplemented),
            ];
            futures_util::stream::iter(chunks).boxed()
        };
        // A store error while the reader keeps reading counts.
        let read = Body::new("test-read-error", failing(), 2, thirty);
        assert_eq!(read.collect::<Vec<_>>().await.len(), 2);
        assert_eq!(outcome("test-read-error"), (1, 0));
        // After the reader stayed away past the request timeout, the client
        // cut the request short for it: cancelled.
        let mut slow = Body::new("test-read-stalled", failing(), 2, thirty);
        assert!(slow.next().await.unwrap().is_ok());
        slow.handed -= Duration::from_secs(31);
        assert!(slow.next().await.unwrap().is_err());
        assert_eq!(outcome("test-read-stalled"), (0, 1));
        // The request timeout runs over the whole request: it's the reader's
        // if the reader was away for most of it.
        // A request timeout on an S3 request that began `ago`.
        let timeout = |ago: Duration| {
            let source = object_store::client::HttpError::new(
                object_store::client::HttpErrorKind::Timeout,
                std::io::Error::other("timed out"),
            );
            let source = Started::mark(source, Instant::now() - ago);
            let chunks = [
                Ok(bytes::Bytes::from_static(b"x")),
                Err(object_store::Error::Generic {
                    store: "S3",
                    source: Box::new(source),
                }),
            ];
            futures_util::stream::iter(chunks).boxed()
        };
        let ran_out = timeout(Duration::from_secs(30));
        let mut paced = Body::new("test-read-paced", ran_out, 2, thirty);
        assert!(paced.next().await.unwrap().is_ok());
        paced.absence.as_mut().unwrap().since -= Duration::from_secs(60);
        paced.handed -= Duration::from_secs(20);
        assert!(paced.next().await.unwrap().is_err());
        assert_eq!(outcome("test-read-paced"), (0, 1));
        // A timeout before the request's deadline, like a retry's on
        // connecting, is the store's, however long the reader was away.
        let early = timeout(Duration::ZERO);
        let mut early = Body::new("test-read-early", early, 2, thirty);
        assert!(early.next().await.unwrap().is_ok());
        early.absence.as_mut().unwrap().since -= Duration::from_secs(60);
        early.handed -= Duration::from_secs(20);
        assert!(early.next().await.unwrap().is_err());
        assert_eq!(outcome("test-read-early"), (1, 0));
        // One the reader waited through is the store's, and so is another
        // error after the same time away.
        let waited = timeout(Duration::from_secs(30));
        let waited = Body::new("test-read-waited", waited, 2, thirty);
        assert_eq!(waited.collect::<Vec<_>>().await.len(), 2);
        assert_eq!(outcome("test-read-waited"), (1, 0));
        let mut other = Body::new("test-read-away", failing(), 2, thirty);
        assert!(other.next().await.unwrap().is_ok());
        other.absence.as_mut().unwrap().since -= Duration::from_secs(60);
        other.handed -= Duration::from_secs(20);
        assert!(other.next().await.unwrap().is_err());
        assert_eq!(outcome("test-read-away"), (1, 0));
        // A storage directory has no request timeout, so a pause can't cause one.
        let mut local = Body::new("test-read-local", failing(), 2, None);
        assert!(local.next().await.unwrap().is_ok());
        local.handed -= Duration::from_secs(31);
        assert!(local.next().await.unwrap().is_err());
        assert_eq!(outcome("test-read-local"), (1, 0));
        // An object deleted mid-read is an answer.
        let gone = object_store::Error::NotFound {
            path: "ws/a/b".into(),
            source: "deleted".into(),
        };
        let deleted = Body::new(
            "test-read-deleted",
            futures_util::stream::iter([Err(gone)]).boxed(),
            1,
            thirty,
        );
        assert_eq!(deleted.collect::<Vec<_>>().await.len(), 1);
        assert_eq!(outcome("test-read-deleted"), (0, 0));
        // A stream read to its end counts nothing; one dropped before it is cancelled.
        let whole = || futures_util::stream::iter([Ok(bytes::Bytes::from_static(b"x"))]).boxed();
        assert_eq!(
            Body::new("test-read-whole", whole(), 1, thirty)
                .collect::<Vec<_>>()
                .await
                .len(),
            1
        );
        assert_eq!(outcome("test-read-whole"), (0, 0));
        let mut part = Body::new("test-read-dropped", failing(), 2, thirty);
        assert!(part.next().await.unwrap().is_ok());
        drop(part);
        assert_eq!(outcome("test-read-dropped"), (0, 1));
        // A stream ending short of the object's size: the store's failure.
        let short = Body::new("test-read-short", whole(), 3, thirty);
        assert_eq!(short.collect::<Vec<_>>().await.len(), 1);
        assert_eq!(outcome("test-read-short"), (1, 0));
        // An empty object's error still counts; read to its end, nothing.
        let empty = futures_util::stream::iter([Err(object_store::Error::NotImplemented)]).boxed();
        let empty = Body::new("test-read-empty", empty, 0, thirty);
        assert_eq!(empty.collect::<Vec<_>>().await.len(), 1);
        let ended = Body::new(
            "test-read-empty",
            futures_util::stream::empty().boxed(),
            0,
            thirty,
        );
        assert_eq!(ended.collect::<Vec<_>>().await.len(), 0);
        assert_eq!(outcome("test-read-empty"), (1, 0));
        // Dropped at its last byte, as a response with a Content-Length
        // drops it, or before its first read, as a HEAD response does.
        let mut sized = Body::new("test-read-sized", whole(), 1, thirty);
        assert!(sized.next().await.unwrap().is_ok());
        drop(sized);
        drop(Body::new("test-read-sized", failing(), 2, thirty));
        assert_eq!(outcome("test-read-sized"), (0, 0));
        // object_store's default request timeout reaches the S3 reader.
        let builder = AmazonS3Builder::new()
            .with_access_key_id("fixture")
            .with_secret_access_key("fixture")
            .with_region("us-east-1")
            .with_bucket_name("grad");
        let Objects::S3(clients) = Objects::s3(builder, None).unwrap() else {
            unreachable!()
        };
        assert_eq!(clients.timeout, thirty);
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

    /// Real object_store errors, not chains built by hand.
    #[tokio::test]
    async fn a_remote_store_s_real_failures_are_described_by_their_kinds() {
        use object_store::{aws::AmazonS3ConfigKey, ClientConfigKey, PutPayload};
        let client = |endpoint: String| {
            let builder = AmazonS3Builder::new()
                .with_access_key_id("fixture")
                .with_secret_access_key("fixture")
                .with_region("us-east-1")
                .with_bucket_name("grad")
                .with_allow_http(true)
                .with_endpoint(endpoint)
                .with_config(AmazonS3ConfigKey::Client(ClientConfigKey::Timeout), "1s")
                .with_retry(object_store::RetryConfig {
                    max_retries: 0,
                    ..Default::default()
                });
            let Objects::S3(clients) = Objects::s3(direct(builder), None).unwrap() else {
                unreachable!()
            };
            clients
        };
        let path = Objects::path("ws/a").unwrap();
        let put = |clients: Arc<S3Clients>| {
            let path = path.clone();
            async move {
                let payload = PutPayload::from_static(b"x");
                clients.internal.put(&path, payload).await.unwrap_err()
            }
        };
        // Nothing listening: a port bound, and held, but not listened on.
        let held = tokio::net::TcpSocket::new_v4().unwrap();
        held.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let port = held.local_addr().unwrap().port();
        let refused = put(client(format!("http://127.0.0.1:{port}"))).await;
        drop(held);
        let logged = described(&refused, true);
        assert!(
            logged.contains("PUT") && logged.contains("connect"),
            "{logged}"
        );
        // A store that never answers.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let mut open = Vec::new();
            while let Ok((socket, _)) = listener.accept().await {
                open.push(socket);
            }
        });
        let logged = described(&put(client(format!("http://{addr}"))).await, true);
        assert!(logged.contains("timeout"), "{logged}");
        // A missing bucket.
        let body = "<Error><Code>NoSuchBucket</Code><Token-0>secret</Token-0></Error>";
        let reply = format!(
            "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let Objects::S3(clients) = fake_store(vec![reply.leak()], |_| ()).await else {
            unreachable!()
        };
        let logged = described(&put(clients).await, true);
        assert!(
            logged.ends_with("HTTP 404 Not Found, code NoSuchBucket"),
            "{logged}"
        );
        assert!(
            logged.contains("PUT in ") && !logged.contains("secret"),
            "{logged}"
        );
    }

    #[test]
    fn a_missing_bucket_fails_a_write_and_misses_a_read() {
        assert!(matches!(
            Failure::NoBucket.for_caller(PUT),
            StoreError::Storage
        ));
        assert!(matches!(
            Failure::NoBucket.for_caller("delete"),
            StoreError::Storage
        ));
        assert!(matches!(
            Failure::NoBucket.for_caller("get"),
            StoreError::NotFound
        ));
    }

    #[test]
    fn a_lasting_failure_is_news_once() {
        let failures = Failures::default();
        let (x, y) = (std::path::Path::new("/x"), std::path::Path::new("/y"));
        let failure = || Some("Opening storage directory /x failed: denied".to_owned());
        assert!(news(&failures, x, failure()));
        assert!(!news(&failures, x, failure()));
        // Another directory opening doesn't end this one's failure.
        assert!(!news(&failures, y, None));
        assert!(!news(&failures, x, failure()));
        // Another failure is news; so is the same one after it ended.
        let full = Some("Opening storage directory /x failed: full".to_owned());
        assert!(news(&failures, x, full));
        assert!(!news(&failures, x, None));
        assert!(news(&failures, x, failure()));
        // It holds at most 64 directories.
        for n in 0..100 {
            let dir = PathBuf::from(format!("/d{n}"));
            news(&failures, &dir, failure());
        }
        assert_eq!(failures.lock().unwrap().len(), 64);
    }

    #[test]
    fn a_logged_store_error_keeps_its_code_not_its_body() {
        use object_store::client::{HttpError, HttpErrorKind};
        // An error whose message ends with its source's, as object_store's do.
        #[derive(Debug)]
        struct Layer(
            &'static str,
            Option<Box<dyn std::error::Error + Send + Sync>>,
        );
        impl std::fmt::Display for Layer {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.0)?;
                match &self.1 {
                    Some(source) => write!(f, "{source}"),
                    None => Ok(()),
                }
            }
        }
        impl std::error::Error for Layer {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                self.1.as_deref().map(|e| e as _)
            }
        }
        let layer = |text, source: Option<Box<dyn std::error::Error + Send + Sync>>| {
            Some(Box::new(Layer(text, source)) as Box<dyn std::error::Error + Send + Sync>)
        };
        let s3 = |source: Option<Box<dyn std::error::Error + Send + Sync>>| {
            object_store::Error::Generic {
                store: "S3",
                source: source.unwrap(),
            }
        };
        // A failed request under object_store's own "Error performing"
        // layers: only its status and a known code, never the body.
        let body = "Server returned non-2xx status code: 404 Not Found: <Error>\
            <Code>NoSuchBucket</Code>Error performing secret</Error>";
        let retry = layer(
            "Error performing PUT http://s3/a in 1ms - ",
            layer(body, None),
        );
        let e = s3(layer(
            "Error performing complete multipart request: a: ",
            retry,
        ));
        let logged = described(&e, true);
        assert_eq!(
            logged,
            "S3 error, error performing complete multipart request, PUT in 1ms, \
             HTTP 404 Not Found, code NoSuchBucket"
        );
        // A code S3 doesn't document is the store's text: not repeated.
        let body = "Server returned error response: <Error><Code>key_secret</Code></Error>";
        let e = s3(layer(
            "Error performing POST http://s3/a in 1ms - ",
            layer(body, None),
        ));
        assert_eq!(
            described(&e, true),
            "S3 error, POST in 1ms, error response, code other"
        );
        // Transport failures give their kinds, a reset connection its io kind.
        let reset = std::io::Error::from(std::io::ErrorKind::ConnectionReset);
        let http = HttpError::new(HttpErrorKind::Interrupted, reset);
        let e = s3(layer("Error getting response body: ", Some(Box::new(http))));
        assert_eq!(
            described(&e, true),
            "S3 error, error getting response body, interrupted, io ConnectionReset"
        );
        // Under object_store's transparent request error, a marked request's
        // HttpError shows only through its mark.
        let timed_out = std::io::Error::from(std::io::ErrorKind::TimedOut);
        let started = Started {
            at: Instant::now(),
            error: HttpError::new(HttpErrorKind::Timeout, timed_out),
        };
        let retry = layer(
            "Error performing PUT http://s3/a in 2s, after 3 retries, max_retries: 3 - ",
            Some(Box::new(started)),
        );
        assert_eq!(
            described(&s3(retry), true),
            "S3 error, PUT in 2s, after 3 retries, timeout, io TimedOut"
        );
        // A response object_store couldn't parse gives nothing of it.
        let e = s3(layer(
            "Got invalid multipart response: ",
            layer("unexpected `secret`", None),
        ));
        assert_eq!(
            described(&e, true),
            "S3 error, got invalid multipart response"
        );
        // A local error, like a full disk, is whole.
        let disk = std::io::Error::other("No space left on device");
        let e = object_store::Error::Generic {
            store: "LocalFileSystem",
            source: Box::new(disk),
        };
        assert_eq!(
            described(&e, false),
            "Generic LocalFileSystem error: No space left on device"
        );
        // Codes S3 documents and MinIO codes are kept; anything else isn't.
        assert_eq!(s3_code("<Code>SlowDown</Code>"), Some("SlowDown"));
        let minio = "<Code>XMinioStorageFull</Code>";
        assert_eq!(s3_code(minio), Some("XMinioStorageFull"));
        let secrets = [
            "key_secret",
            "deadbeef0123",
            "ABCDEF0123",
            "QUJD+/=",
            "Je7MtGbClwBF2Zp9Utk",
        ];
        for secret in secrets {
            let body = format!("<Code>{secret}</Code>");
            assert_eq!(s3_code(&body), Some("other"), "{secret}");
        }
        assert_eq!(s3_code("<html>Bad Gateway</html>"), None);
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
            Err(Failure::NoBucket) => "no bucket",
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
