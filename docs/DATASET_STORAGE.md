# Dataset storage: Parquet segments, folded by DuckDB

This document specifies how `grad` stores dataset versions and how every reader and writer
uses them. It replaces gzip JSONL parts (`*.jsonl.gz`), the API's in-memory merge index and
the trainer's on-disk JSONL merge. The target is datasets of billions of records, synced
every minute from observability sources, filtered without loading them, and streamed into
training and evals with bounded memory.

The design stays inside the self-hosting invariant: PostgreSQL and S3-compatible storage are
the only services. DuckDB runs embedded in the Python workers, and the API reads small pages
with a pure-JS Parquet reader (`hyparquet`) using S3 range reads.

## Summary

- **Ingest parts** are Parquet segments (zstd, typed columns, a JSON payload column) written
  by pushes, imports, syncs and score writes. PostgreSQL is the catalog.
- **One place merges.** A **fold job** (job kind `dataset`, Python + DuckDB) folds a version's
  new ingest parts into the dataset's merged state. The fold is per-field "last write wins by
  `id`", with late scores. A version is readable once folded.
- **Readers never merge parts.** A readable version is a **base** (bucketed, one row per id,
  time-sorted) plus at most one **delta** (one row per id). The TypeScript readers (API
  pages, the eval worker) and the Python readers (trainer, dataset jobs) do one thing: a delta
  record replaces the base record with the same id, a delta score update overlays its scores,
  and delta-only pending ids stay hidden.
- **Freshness.** A small dataset's version is readable seconds after the commit. A large or
  constantly syncing one takes up to a few minutes, because its folds are throttled. A version
  is `pending` until folded, then `ready`. Reads, runs and evals use ready versions.
- **Buckets.** A dataset has 1 bucket until a major fold past about 4M rows splits it
  into **64** (the top 6 bits of `id_hash`). It stays at 64 afterwards. The top-bits scheme
  keeps a later raise possible.
- JSONL exists only at the edges: push, import and download. Downloads default to JSONL and
  take `format="parquet"`.

## Optional Cloud storage for inline parts

A trusted Cloud caller can inject `WorkspaceObjects` with `Store::with_workspace_objects`
on an isolated store. Auth-only stores reject this at setup. No server configuration enables it. The adapter handles encryption
and authentication outside Grad. It receives the workspace UUID, object kind, lowercase
SHA-256 and length of the plaintext Parquet bytes. Reads also require the workspace key
version and immutable S3 version ID returned by the write.

To start encrypted writes, call `Store::push_encrypted_batch` explicitly or
enroll a single new dataset in a trusted Cloud embedding. Load the Cloud
configuration with `Config::from_env` and `AUTH_MODE=cloud` before calling
`Config::set_dataset_canary`. The records handlers bind the reader and writer to the
authenticated actor after checking the required dataset scope. Enrollment
reserves one name in one workspace identified by its canonical UUID. Choose
a new name outside the generated training snapshot namespace (`input-`
followed by 48 hex digits). Start with an inline records push. Existing
legacy and pre-created empty datasets are rejected. Push to the canary by
name. Using the canary ID as a name returns HTTP 422 to prevent creation of
a separate unencrypted dataset. Reads by name and ID share a limit of
four concurrent canary reads per server. Excess canary
reads return HTTP 503 before fetching parts. Retry with backoff. This leaves
six of the ten snapshot slots available to other datasets even when the
private service stalls.

Set enrollment to false to prevent new creation while retaining encrypted
reads and appends. Keep the binding installed. An inline push that would
create the dataset while enrollment is paused returns HTTP 409 `conflict`.
Wait for enrollment to resume before trying to create it. The same conflict
applies to an existing legacy or empty dataset, which needs a different
canary name. Empty dataset creation, pushes with `upload_id`, imports,
source connections and views targeting the reserved name or its current
dataset ID return HTTP 422 even when enrollment is paused. After deletion,
the old ID is no longer reserved. Always write to the configured name.
Filtering, rendering and exporting encrypted parts return HTTP 409
`encrypted_dataset` before reading the private object.

The optional `DatasetTransport` uses mutual TLS to the fixed internal data
service with a dedicated trust root and no redirects, proxy or HTTP retries.
It needs a trusted admission callback bound to the authenticated actor, exact
object and client certificate. No customer bearer or workspace key travels on
this channel. Install readers everywhere before enrolling a writer. This
transport handles only inline dataset parts. It does not enable worker access,
model storage or decryption of exports.

Installing the adapter alone leaves ordinary pushes, training snapshots and worker imports
unchanged. Wait for pending versions and active consumers, including eval writebacks,
to finish before opting in. Replaying a plaintext batch through the encrypted
writer returns a conflict. An existing plaintext part cannot serve as proof
of encrypted publication. Migrate existing parts separately.
Once a dataset has encrypted parts, every new inline part must use the adapter.
Worker imports, provider syncs and evals are rejected before queueing. A scheduled
sync pauses its source without blocking other sources.
The writer checks the combined preview budget (100,000 rows, 32 MiB stored and
32 MiB decoded) before publishing an object. Exceeding the limit returns
HTTP 422 with code `encrypted_dataset_too_large`.

For these parts, `grad_dataset_parts.key` holds `/encrypted/v1/` followed by a JSON
reference. The leading slash excludes it from regular object access and signing.
The row digest still identifies records for deduplication. The records endpoint can
read mixed histories. Missing adapters, invalid references, and mismatched plaintext
fail the read. A missing pinned object or failed integrity check is an invalid
part internally. The API returns a generic internal error to avoid exposing
storage details. Each adapter read or write times out after ten seconds and
returns unavailable. Initial encrypted pushes, later pushes, inline imports
and direct record appends to encrypted datasets share the same history limits.
Each write starts with 15 seconds for history catalog queries and verified
object fetches, plus 100 ms per active part with a storage key. The allowance
for starting a read is capped at 45 seconds. Parquet decoding, merging,
encoding and the final projected-size check are outside that budget.
PostgreSQL limits each history query and the projected-size check to two
seconds or the session's shorter timeout.
The writer restores the previous transaction setting before staging. Part
insertion, metadata updates and commit use the original database limits.
Internal evaluation score updates keep their existing per-operation timeouts.

Pool checkout, the ten-second upload and both cleanup intent queries have
independent limits. Each intent insert or delete has a two-second client
deadline. The writer claims the intent with a transactional delete before
upload. A locked intent or conflicting table lock returns HTTP 503 before
any object bytes are sent. This includes evaluation score writes so that
an evaluation completing under contention can roll back atomically without
waiting on maintenance while holding dataset locks. The adapter must enforce
any earlier grant expiry.

Each append writes only the incoming batch. It still reads the active parts
in order to merge feedback and calculate the visible count. Only successful
history operations count toward the aggregate budget. A final read that
finishes within its own deadline can use up the allowance and still succeed.
If another history read is needed after that, the write returns HTTP 422
with `encrypted_history_budget_exceeded` before upload. Avoid automatic
retries. Check storage latency first. If the limit persists,
shorten the active history or move the records to a new encrypted dataset.

Before opting in a dataset, check that its history fits its own allowance.
For example, 20 active parts with storage keys allow 17 seconds of history
I/O. The 45-second cap applies from 300 such parts. A legacy plaintext read can
use the remaining allowance, with a ten-second minimum. This can hold
the dataset lock for up to 45 seconds on one stalled read. Encrypted
transfers retain their ten-second limit. The history budget plus a final
wait can take up to 55 seconds. Allow extra time for locks, decoding,
encoding, upload and publication. A push can commit after the default
60-second SDK timeout. Reuse the same idempotency key on retry.

A transfer, catalog or PostgreSQL statement timeout during history reads
or the projected-size check returns HTTP 503 even for long histories.
On encrypted pushes, a failed connection or a disconnect before response
headers during a legacy S3 read also returns 503. An HTTP error response
from S3 follows the normal storage error handling. Use bounded retries
with backoff. If connection failures persist, check the endpoint, DNS and
TLS configuration. A slow operation can keep hitting its individual
timeout before the aggregate budget runs out.

Appending neither compacts nor migrates earlier versions. Any pre-existing
plaintext remains. New native ingest parts keep increasing sequence numbers
across Arrow batches. Published versions retain their existing traversal
order so cursors and resumed evaluation task indexes stay valid. Older native
parts can have repeated sequence numbers across batches. Reordering those
parts would also change which duplicate records and scores win on read.
Rebuilt snapshot plans retain the original numbering within each 16,384-row
batch. This keeps the base file's size and object key stable when another
replica refreshes a signed URL during an upgrade. Workers read these base
rows in physical file order, independent of sequence numbers.

Converting a legacy JSONL part with more than 16,384 rows can produce
different Parquet bytes and a different object key.
Conversion retries check the original JSONL key and part ID before
updating the catalog. Use the key recorded in the published plan or catalog
when reading an existing version.

PostgreSQL retains the visible record count for each ready version after merging
updates. Reading that count, readiness or version needs no object access. Dataset
names, arbitrary dataset metadata and object sizes and digests also remain visible
in the catalog. Treat user-supplied metadata as potentially sensitive. Do not copy
row payloads or row attributes there to accelerate queries.

Filtered counts and folds need the underlying Parquet data. DuckDB cannot read these
encrypted objects directly. Keep encrypted writes disabled for production until
authorized workers can read pinned Parquet through a trusted decrypting reader,
protect temporary spill and encrypt derived output. Worker folds, training plans
and exports currently reject encrypted parts.

Before upload, the writer commits a unique `/encrypted/pending/` entry to
`grad_content_cleanup` with the workspace, kind, length and digest. Budget up to two
extra PostgreSQL connections per encrypted writer pool. They open on demand
and are shared by all clones, independently of publishing transactions.
The two-second insert timeout starts after the pool supplies a connection.
The intent deletion commits only with the version reference.
A failed upload, lost response, publication timeout or rollback leaves a
pending entry. Legacy maintenance skips both pending entries and deleted
encrypted version references because their queue deadlines are infinite.
No automatic cleanup currently processes these entries. An uploaded object
can remain in storage indefinitely.

Before rollout, the trusted Cloud storage service must reconcile these entries.
A failed intent claim can leave an entry without an upload. Clear such an
entry only after verifying that no upload started or can still start for
that attempt. A missing response alone cannot establish this.
For uploads, the reconciler must match the workspace, kind, digest and
length to the upload result, identify the exact immutable version, and rule
out in-flight publications and live references, including retries of the
same content. If the version
or ownership is uncertain, keep the entry and the object. Age alone cannot
establish that a version is safe to delete. Only clear an orphan's entry
after confirming the exact version is gone. Never send these entries to
legacy path-based deletion.

## Model storage on the same isolated store

Installing the reader leaves existing artifact and checkpoint writers unchanged.
Only store tests can enable encrypted model publication. The
`Store::with_encrypted_model_writes` constructor is excluded from normal builds
until workers can restore encrypted checkpoints. In these tests, training
results, artifact imports, trainer exports and
run, trainer and device checkpoints store immutable references in
`grad_artifacts.storage_key`. The same pending entries protect model uploads.
Dataset writes claim the entry before uploading. Model writes can upload
before acquiring a job lock, then claim the entry in the transaction that
publishes the verified version. If that claim fails, the entry remains for
reconciliation.
A trainer retry at the same sequence reuses the first live checkpoint
even if repacking produces different bytes. Closing the trainer makes that
checkpoint permanent. If the save has expired, closing the trainer publishes
a new checkpoint and leaves the old one expired. Racing uploads can leave a
pending entry for reconciliation. The catalog digest and size describe the
actual bundle. The writer buffers whole objects. On this
store, worker tickets for published bundles over 64 MiB return HTTP 422.
An interactive trainer skips an oversized autosave with a warning and keeps
running. An oversized explicit save fails that operation. Parking and closing
require current state, so the trainer reports failure if the required checkpoint
exceeds the limit.
Device checkpoints and device model archives use the same `artifact_import`
staging ticket and execution identity check. The Rust SDK marks checkpoint
tickets with `X-Grad-Device-Checkpoint: 1` so this store rejects oversized
checkpoints before issuing a PUT URL. The CLI keeps the local recovery
file. Older clients or servers can still stage the file before rejection.
Checkpoint publication checks the staged size before reading the bytes.
For both device and registered worker results, the 64 MiB limit applies
to the repacked model. The importer can remove files from the original archive.
An oversized repacked model fails the import. The device or registered run
keeps its completed training status and reports the publication failure and
import ID in its error field. For managed runs, an oversized required final
bundle fails the run. Oversized exports and imports fail without retrying.
A budget or balance stop retains its status and reason
when the optional final bundle is too large. A staged size or digest mismatch
fails an artifact import with `invalid_artifact`. For checkpoints it returns
HTTP 422 so workers can distinguish bad data from a lost lease. The same
size limit applies when promoting a legacy checkpoint through the encrypted
writer. Legacy downloads and ordinary self-hosted writes keep streaming.

Authenticated artifact downloads and owner-authorized device restores check
the reference against the workspace, kind, digest and size before returning
verified bytes. Each process permits four inline responses at a time (up to
256 MiB of verified payload). A slot stays occupied through the last buffer
slice. A separate four-slot limit covers encrypted model staging from the
first read through upload. A cancelled blocking read keeps its slot until
it exits. Both limits reject excess requests with HTTP 503
before fetching the object. These bounds exclude transport and adapter overhead.

For larger downloads only, a trusted Cloud adapter can return a
`StagedDownloads` implementation from `WorkspaceObjects::staged_downloads`.
The default rejects downloads over 64 MiB before reserving any blocks.
The optional receiver reserves the full size against a separate 512 MiB
per-process RAM budget before fetching. It accepts chunks up to 256 KiB and
keeps the entire model in private memory until verification. The adapter must
enforce the earlier grant deadline and call `commit` only on the authenticated
data service's final publish. EOF alone discards the transfer. No HTTP body is
available until the adapter succeeds within 45 seconds and Grad verifies the
complete length and SHA-256. This leaves 15 seconds of the default SDK header
timeout for other work. Grad discards unsent blocks after 30 seconds without
the HTTP transport requesting a block or ten minutes from response creation,
whichever comes first. The next poll fails the stream. Progress can extend
only the idle deadline.
Blocks already handed to the transport stay charged until their last slice
drops. Restrict deployment to trusted hosts with swap and core dumps disabled.
No transport is installed by default.

Encrypted training checkpoint registration checks the lease before staging
and again under the job lock before publication. The 30-second staging
deadline covers the size lookup, one verified body read and the upload.
A retry for the same attempt, step and digest can reuse the recorded
checkpoint even after the staging object is gone. Import and promotion still
hold row locks during bounded storage I/O and check the lease or expiry
again before commit. Losing the lease leaves the unpublished upload for
reconciliation. Promotion requires the model writer
for an encrypted source. It reads the pinned checkpoint and writes a new
artifact version, even for identical bytes. On an opted-in store, promotion
of a legacy run checkpoint verifies its job path and contents before publication.

Encrypted references cannot be used for download tickets, serving pins or
worker URLs, including resume and base-model downloads. Continued training
rejects an encrypted base at planning and enqueue time. If the base becomes
unsupported later, the claim fails that run so the next poll can advance.
An active attempt can keep running after saving an encrypted checkpoint.
If a preemption or lost lease leaves retries, the run stays queued with
the latest encrypted checkpoint pinned. The scheduler skips the run and
counts it as blocked. The run exposes the reason in `queue_message` and
leaves the workspace queue slot free. It can be cancelled and does not
request another GPU or rewind to an older plaintext checkpoint. Repeated
resume requests leave the hold intact. Authenticated checkpoint delivery
and releasing these holds are required before enabling the writer.
For interactive trainers, an older autosave cannot replace current state
on drain because acknowledged updates may be missing.

Checkpoint expiry records immutable references for trusted reconciliation.
On versioned stores, published encrypted run and interactive trainer
checkpoints and live trainer exports qualify only the staging key matching
the recorded workspace, job, attempt and digest for legacy version cleanup.
The orphan and live-reference checks still apply. Version purge waits for
the run or trainer to finish, except for a queued run waiting for secure
resume. Its published encrypted checkpoint already preserves the bytes, so
the matching staging upload can be purged while it waits. Unpublished
uploads need separate cleanup.

There is no startup wiring. Upload staging and temporary files still contain
plaintext. Before rollout, Cloud needs a service adapter, protected staging,
streaming uploads for larger bundles, trusted worker and serving delivery, and cleanup
of expired, unreferenced and failed-publication versions.

## Records and the merge rule

A `DatasetRecord` (`spec/openapi.yaml`) can include versioned provider data in
`raw`. Stored rows are of two kinds:

- `record`: a full record (content plus optional `scores` and `expected_output`).
- `update`: a score update (`dataset.score()`, eval scoring, a source's late feedback). It has
  only `id`, `scores` and/or `expected_output`. On the wire it is still
  `metadata.score_update: true`; on disk the flag becomes the `kind` column.

A dataset's merged view holds one record per `id`:

1. **Content**: the latest `record` row for the id. Its payload, `timestamp`, `session_id`,
   `source`, `tags`, `metadata` and score filter win as a unit.
2. **Scores**: per score name, the latest write across `record` and `update` rows.
3. **`expected_output`**: the latest non-null write across both kinds.
4. An id with only `update` rows (feedback ahead of its trace) is **pending**: kept in the
   fold, invisible to readers until a `record` row arrives.
5. **Score filter** (`metadata.score_filter`, a source's `has_feedback` / `min_score`): a merged
   record is visible only once its merged scores pass the rule, and the key is removed from
   what readers see. Folds keep records that don't pass yet, since a later score may admit
   them.
6. **Legacy reset**: the writer drops rows before a reset marker within its part and sets `resets`
   on the part. The fold starts over from the last resetting part. A source's current full rescan
   merges the fetched history and leaves records missing from the response alone.

"Latest" means ingestion order: part order in the version, then `seq` within the part.

**One intentional change.** Previously, a score update that arrived *before* its trace was
applied on top of the trace's own scores. That made the merge non-associative. The rule is now
plain per-field last-write-wins, so a merged delta over a merged base equals the merge of all
their rows. The two rules differ only when a score name is written both by an update ingested
before the trace and by the trace itself.

Every row has an id. Writers give id-less records a deterministic id (`pushRecordIds`,
`PartWriter`).

## Provider syncs

Provider sync compares revision fingerprints from the affected IDs' Parquet buckets before
reading payloads. A changed row holds the remapped training fields and versioned provider objects.
The provider snapshot replaces the previous provider mapping. Scores added by Grad scoring jobs
continue to fold according to their write order. Rows with feedback but no eligible trace stay
hidden until the sync can merge them with trace content.

A sync waits in the queue (not on a worker, for at most 10 minutes) until its
dataset's latest version is folded, and pins the latest readable version. Only workers that
declare the `source_merge_sync` claim capability get syncs, and only `dataset_provider_snapshots`
workers get the jobs that read records (training runs, evals, folds, filters and exports): an
older worker would ignore a sync's provider snapshot and pending rows. Exports also need
`export_include_raw`. So an older worker never runs one during an upgrade. Records a legacy scheduled sync left waiting are published at a merge sync's first
lookup, which then repins to the new version. The worker stages
bounded batches and reads existing records from the pinned version. The publish transaction checks
that the dataset still matches that version, commits the changed Parquet parts, and advances the
source checkpoint. When other writers (another source, a push, scores) committed since, the sync
rebases: it commits on top of them when none of their parts wrote an id it staged. An overlap is a
lost race, which retries against a newer dataset version. When the check can't be decided cheaply
(more than 100k rows on either side, a reset, legacy JSONL parts), the sync fails without counting
against the source and keeps its checkpoint: the source's next sync resumes it (a full rescan stays
pending as the next sync; a repair, replay or manifest import is run again by hand). So does a sync
whose attempts all ran out because the dataset kept changing. An identical replay commits no parts and
creates no dataset version. Timestamp repairs and recent reconciliation ranges use the same merge.
Staged Langfuse manifests have an independent checkpoint.

The version list reads the catalog and import outcome. Versions that never folded have no ready
row count. A minor fold over a base can report an estimate, which the API marks as such.
Record inspection can target one ID in a ready version, read as the listing reads it
(see Provisional reads); a sync's own lookups merge base and delta exactly. Default responses and exports omit `raw`.
An explicit `include_raw` lets a caller retrieve the provider objects without changing the model input.

## Segment file format (`grad.dataset/2`)

One Parquet file. Workers write zstd (level 3) with the page index. The API writes its small
push and score parts with snappy, since no pure-JS zstd encoder exists, and folds rewrite
them as zstd.

| Column | Parquet type | Notes |
| --- | --- | --- |
| `id` | `BYTE_ARRAY` UTF8, required | Record id. |
| `id_hash` | `INT64` `UINT_64`, required | First 8 bytes of `md5(utf8(id))`, big-endian. |
| `seq` | `INT64`, required | Arrival order within the file. |
| `kind` | `BYTE_ARRAY` UTF8, required | `record` or `update` (dictionary-encoded). |
| `ts` | `INT64` `TIMESTAMP_MICROS` (UTC) | Parsed from `timestamp`; null when absent or unparseable. Base sort key. |
| `session_id`, `source` | `BYTE_ARRAY` UTF8 | Copied from the record. |
| `tags` | `LIST<UTF8>` | `metadata.tags` when it is a list of strings. |
| `scores` | `MAP<UTF8, DOUBLE>` | Record or update scores. |
| `metadata` | `MAP<UTF8, UTF8>` | Each value is the JSON of the original value (`"prod"` → `"\"prod\""`), so filters compare exactly and values round-trip. `score_update`/`score_filter` are not stored here. |
| `score_filter` | `BYTE_ARRAY` UTF8 (JSON) | The source score-filter rule, or null. |
| `expected_output` | `BYTE_ARRAY` UTF8 (JSON) | SQL NULL when absent, `'null'` for an explicit null. |
| `payload` | `BYTE_ARRAY` UTF8 (JSON) | Every other field, in the record's key order. Null for `update` rows. |

A JSON payload is the simplest exact round trip. The record union has twenty-odd optional
fields with arbitrary nested JSON, and nothing filters on payload fields. `timestamp`,
`session_id` and `source` stay in the payload as written. Decoding a record is
`{id, ...JSON.parse(payload), scores, expected_output, metadata}`.

**Layout.**
- **Ingest parts** of more than 64k rows are sorted by `(id_hash, seq)`. Smaller parts keep
  arrival order. Workers cap a part at 1M records or 128 MiB of JSON.
- **Base files** hold one bucket each, sorted by `(ts, id_hash)` and split at 4M rows, so
  time filters prune by file and row group.
- **Delta files** hold one bucket each, one row per id, in arrival order (each id at its latest
  content). A small dataset therefore reads back in push order.
- Row groups are at most 64k rows or 64 MiB. Data pages are 1 MiB, with statistics and the
  page index, so the API decompresses only the pages a request needs.

**Keys and integrity.** Ingest parts live at `ws/<ws>/datasets/<dataset>/<sha256>.parquet`,
where `sha256` is the content hash of the part's records as JSONL. Identical pushes therefore
dedupe. Fold outputs are job blobs (`ws/<ws>/jobs/<job>/<attempt>/<sha256>`). Uploads are
checksum-bound presigned PUTs, and readers rely on Parquet's footer and page headers to catch
corruption.

## Catalog (PostgreSQL)

- `grad_dataset_parts` stays the table of ingest parts, so staging, idempotent pushes and a
  source's settled parts are unchanged. It gains `format` (`parquet`, or `jsonl` until
  converted), `rows`, `updates`, `min_ts`, `max_ts` and `score_names`. Registration sets
  `import_validated` after checking the checksum and decoding the part in batches. A worker
  must restage unverified parts from an older server before publishing a new version.
- `grad_dataset_folds` (`id`, `dataset_id`, `kind` base|delta, `version`, `bucket_bits`,
  `rows`, `records`, `bytes`) and `grad_dataset_fold_files` (`fold_id`, `bucket`, `ordinal`,
  `key`, `rows`, `records`, `bytes`, `min_ts`, `max_ts`). A base fold reuses the file rows of
  the buckets it didn't touch.
- `grad_dataset_versions` (`dataset_id`, `version`, `state` pending|ready|superseded,
  `record_count`, `base_fold`, `delta_fold`). Each commit (push, import, sync, score) inserts a
  `pending` row. A fold of the head makes it `ready`, and pending versions before it become
  `superseded`: they were never folded on their own and can't be read.
- `grad_datasets.ready_version` (on the wire as `Dataset.ready_version`) is the latest ready
  version. `record_count` is exact once ready.

At 1B rows the catalog holds 1,024 buckets of about 1M rows (4 base files of 256k each) per base fold,
at most 1,024 delta file rows, and the ingest parts since the last fold. The scale report
measures this.

## Folds

A fold job claims the dataset's latest ready state and the parts committed since, decides the
mode, and writes:

- **Minor fold** (the common case): delta ⊕ new parts → new delta, one file per bucket. Its
  cost is proportional to the delta, not the dataset.
- **Major fold**: base ⊕ delta ⊕ parts → new base. Only touched buckets are rewritten; the
  others keep their files. It triggers when the delta's rows exceed
  `min(GRAD_DATASET_MAJOR_FOLD_RATIO × base rows, GRAD_DATASET_MAJOR_FOLD_ROWS)` (defaults 0.1
  and 20M rows). A dataset without a base gets a one-bucket base once its delta passes
  `GRAD_DATASET_BASE_MIN_ROWS` (100k), so later folds rewrite the delta, not the whole dataset.
  A major fold whose result passes 4M rows splits the dataset into 64 buckets. Past that the
  bucket count grows with the data, two bits (4×) at a time, so a bucket keeps at most 1M rows:
  64 buckets to 64M rows, 256 to 256M, 1,024 to 1B, at most 4,096. A bucket's merge then stays
  bounded. Measured in a 2 GiB worker with DuckDB at 820 MB: a 2M-row bucket peaked at 1.4 GB,
  and a 4M-row bucket ran DuckDB out of memory. A fold partitions its inputs into at most 64
  groups of buckets, and each bucket keeps its own hash range of its group's files.
- Measured before the base floor (scale smoke, 350k rows): every fold rewrote the whole delta,
  so a 2,905-row late-score push into it took about 13 s and wrote 144 MB.
- The absolute cap keeps every minor fold bounded: at 1B rows the delta never grows past 20M
  rows. A sustained 1M events/hour into a 1B-row dataset therefore triggers a major fold about
  every 20 hours (measured in the scale report).

**Scheduling.** A commit queues a fold unless one is queued or running for the dataset (a
unique index keeps it to one across replicas). A fold that fails backs off before the next: 1
minute, doubling, at most an hour. Its worker hands an attempt back when storage refuses a read
plan's presigned URL (403), so the next attempt gets fresh URLs. A split dataset (a base of 4M
rows or more) folds at most every `GRAD_DATASET_FOLD_INTERVAL_SECONDS` (120): a commit within
the interval of its last fold leaves the fold to maintenance, so a constantly syncing large
dataset rewrites its delta at most every two minutes, never per sync. The
maintenance loop queues folds for any pending version a commit missed.

**Concurrent writes.** A push merges inline only when the ready history fits the preview
limits. Larger histories and pending imports use a separate worker-published version. At 32 outstanding versions new
pushes receive a retryable `dataset_busy` response. A score writeback releases its evaluator
lease immediately and reports completion once the scored version is readable.

**Compatibility and previews.** Before claiming an incremental import into a legacy dataset,
the server converts one JSONL part per poll, up to 32 MiB compressed and uncompressed per
part. Larger parts require a replacement import. Record previews, filters, rendering and
exports still merge raw parts. These APIs return `dataset_preview_too_large` (422) above
100,000 input rows or 32 MiB of stored or decoded input since the last reset. Provider
lookups on a folded version scan matching buckets one file at a time, retaining only
requested IDs within the decoded byte limit. Queries by ID without an exact folded
version scan active Parquet parts with the same retention limit. An empty lookup checks the version pin only.

**Bounded disk.** A fold downloads the delta and the new parts (at most the delta cap), then a
major fold takes the base one input bucket at a time: download it, write the new bucket files,
upload each as it's written, and delete both. A worker's disk holds the delta plus one bucket's
input and output, never the whole base. If a new delta leaves too little room for the
next version, the worker first compacts the delta into a temporary base checkpoint.
Existing published versions retain their original file references.

**Freshness limit.** One fold runs per dataset at a time, so versions committed during a major
fold become ready only after it, plus one minor fold. At 1B rows a major fold rewrites up to 64
buckets of about 15.6M rows. At the measured ~30k rows/s per worker (a 2M-row major fold in
66 s), that is about 9 minutes per bucket and 9–10 hours for all 64 (inferred), every ~20 hours
at 1M events/hour. Reads stay available throughout, at the last ready version. A fold this
long outlives the credentials that signed its base URLs (EKS Pod Identity: a few hours). On a
403, the worker asks `GET /v1/trainer-jobs/{id}/dataset` (lease-checked) to sign them again and
retries only that bucket. Fanning a major
fold out by bucket across workers (future work) would cut this to about one bucket's time.

**Bounded memory.** DuckDB 1.5 spills joins, plain aggregates and narrow sorts, but not an
aggregate whose state holds payloads (`arg_max` of the content struct) or a sort or window of
payload-wide rows: measured, a minor fold needed about 15 KB of RAM per delta row, and a 2 GB / 4
thread sort of 1M trace rows passed and of 2M failed. So the worker's SQL never holds payloads
in an aggregate, a sort or a join's build side:

- the delta merge groups only a pointer to each id's latest content row plus its scores and
  expected output, then joins the content back with that narrow table as the build side (a
  version's read plan skips this: its delta is merged already);
- base rows join only narrow delta facts, and (in a major fold) delta rows only the narrow base facts of their ids;
- an ordered write or read sorts at most `GRAD_DUCKDB_SORT_CHUNK_ROWS` (250k) rows at a time: a
  narrow window over the sort keys picks chunk edges, one streaming pass writes chunk files,
  and each chunk is sorted on its own.

**One read of each input.** A fold first partitions its changes (the delta and new parts), and in
a split the parent's base, into files per output bucket in one streaming pass (pyarrow, a few
threads, one input open at a time). Each bucket's merge then reads only its own files, so a fold
never scans an input once per bucket, and open files don't grow with the part count. Measured,
the 1→64 split of 10M trace rows (a 4M base plus 114 parts) in a 2 GiB / 2 CPU worker: 75.9 GB
read and 928 s, against 301.7 GB and 2,281 s before; peak RSS 1.5 GB.

**Bounded at any input size.** Three things kept a fold's memory independent of its input:
- the partition's bucket files carry no statistics, and each bucket starts a new file every 128
  row groups. An open writer keeps every row group's metadata until it closes. Without the cap
  that grew about 20 MB per million rows, and a 94M-row fold passed 2 GiB.
- each bucket merges on a fresh DuckDB connection. One connection kept across buckets held
  memory outside its limit that grew bucket after bucket.
- a backlog folds in chunks (below).

**Chunks.** One fold takes at most `GRAD_DATASET_FOLD_MAX_ROWS` (16M) or the base's size,
whichever is larger, of pending rows, and at most `GRAD_DATASET_FOLD_MAX_PARTS` (10,000)
parts. The cut is at whole versions, and always at least one.
- Each chunk commits its last version as ready, and its completion queues the next chunk at
  once, the last one too (a backlog skips the split throttle). Data becomes readable as it goes,
  and a failed attempt retries one chunk, re-downloading only that chunk's inputs.
- Because a chunk is at least the base, the base at least doubles per major fold. A fixed 16M
  chunk made every chunk a major fold that rewrote the whole base. On the 100M run's fold 2 (a
  6M base plus 16 versions of 5.9M), that meant 8 folds and 471M rows written; scaled chunks
  need 4 folds and 224M (derived from the fold policy).
- A chunk is at most `GRAD_DATASET_FOLD_MAX_CHUNK_ROWS` (128M) rows, however big the base. A
  fold's worker holds its change inputs on disk, about 450 bytes a row of Parquet, so about 58 GB
  at the cap. The base streams one input bucket at a time. Past the cap, a backlog on a bigger
  base folds in 128M chunks, each rewriting the base.
- A version folds whole. Before advancing the dataset head, the server rejects an import
  above 10,000 parts, 128M rows, or `GRAD_DATASET_FOLD_MAX_INPUT_BYTES` (57.6 GB by default).
  The limit applies per incoming version. A worker compacts an expanded delta separately
  before taking the next version. An existing delta or previously accepted version can
  exceed a subsequently lowered limit and still runs alone. Reserve disk for the largest
  outstanding input, the base bucket and temporary files.
- Past 64 buckets, a fold partitions into 64 groups, and each bucket's merge opens its group's
  files. Measured at 1,024 buckets (200k rows of 2 KB): 55 s, against 48 s with one group per
  bucket. That's per-bucket overhead, not data read: the hash filter is pushed into the scan.
- A base file holds at most 256k rows, so a bucket (at most 1M rows) spans a few files sorted
  by time, and a time-range read skips files by their min/max timestamps.

**Progress.** A fold logs each step: its inputs downloaded, its partition, and its buckets
(done/total) at most every 30 s. As chunks commit, `grad_dataset_unfolded_age_seconds` falls.

Measured on this design (trace-shaped rows, `GRAD_DUCKDB_MEMORY_LIMIT=1GB`, 16 threads): a
minor or major fold of 2M rows (1M ids) peaks at about 2.4 GB RSS, the same as at 1M. Before
these changes, a 600k-row fold failed at 1 GB. The per-id aggregate of the delta merge runs
over hash sub-ranges of at most `GRAD_DUCKDB_SORT_CHUNK_ROWS` rows, because its ordered score lists
don't spill. By default DuckDB gets 40% of the container's memory (cgroup), at most 4 GB, and its
CPU quota.

**Provisional reads.** A minor fold never reads the base, so it can't merge a re-sent record's
delta row with that record's base scores. Readers therefore read a delta record exactly as the
delta has it (its content, and the scores and expected output of the delta's own rows), and they
never look up base rows. A base record that only score updates touched is still overlaid
exactly, from the delta's narrow facts. The one inexactness is a record re-sent since the last
major fold: score names that only its base row has are hidden until the next major fold, which
merges base and delta exactly and restores them.

Example: a router-labelling job writes `route` scores with `dataset.score()`, and the trace's
source later re-syncs the same trace with a late span. Until the next major fold, that record
reads with its new content but without `route`. After the fold, it has both.

**Counts.** A major fold counts exactly from its files. A minor fold counts the base's records
plus the new delta's visible records: exact for a dataset without a base, and otherwise an upper
bound (a re-sent record counts twice) until the next major fold. The overcount is at most the
delta's size.

**Idempotent and fenced.** Outputs are content-addressed uploads. `/complete` lists them, and
the server commits the fold, the version's `ready` state and its count in one transaction.
That transaction only commits while the version is still pending, so a stale fold changes
nothing. A crashed attempt's uploads are orphans for the existing blob sweep.

**Backlog.** `grad_dataset_unfolded_age_seconds` is the age of the oldest pending version
across datasets (one series, for low cardinality). The chart's PrometheusRule warns when it
stays above 15 minutes.

## Reading

**Rust** (`server/store/src/segments.rs`). The API decodes Parquet segments and merges updates in ingestion order. Paths that materialize the full dataset need enough memory for the decoded rows, including recovery of pre-upgrade versions.

**Python** (`grad_trainer/dataset_sql.py`): the same overlay in SQL, per bucket. Filters on
merged columns are pushed into the base scan where that is correct. The trainer materializes
the merged version into one local Parquet file (`MergedDataset.from_plan`) and reads it a row
group at a time. Dataset jobs (PR 3) read through the same plan.

**Worker read plan.** `GET /v1/trainer-jobs/{id}/dataset?attempt=` returns a `DatasetReadPlan`
of presigned GETs: the base files per bucket and the delta files. The URLs ask for 7 days
(S3's maximum), but a URL signed with temporary credentials (EKS Pod Identity) dies with them:
a worker that gets a 403 hands the attempt back, and the next claim fetches a fresh plan.

## Filters, samples and exports

These are dataset jobs too (same kind, ops `filter` and `export`), so the API never scans a
version.

**Reading in place.** A filter or export job reads the version's Parquet over its presigned
URLs with DuckDB httpfs (installed in the worker image) instead of downloading it, so it fetches
only the columns and row groups a query needs. A filter with `created_after`/`created_before`
also gets a plan without the base files outside its range. If httpfs can't load, a file can't
be opened, or a read fails partway (an expired URL), the job downloads the files and starts
over. Measured on a 1M-row, 430 MB base:

| Filter | In place | Downloaded |
|---|---|---|
| `created_after` (5% of rows, the latest) | 31 MB | 430 MB |
| `correctness >= 0.97` (0.2% of rows) | 431 MB | 430 MB |

A score or metadata filter still reads about the whole version. Its matches fall in every row
group (64k rows), the map columns have no statistics to skip on, and DuckDB reads a row group's
payload whole. Only a match rate under about one per row group would let it skip.

- **`POST /v1/datasets/{name}/filter`** validates the filter, then in one transaction creates
  the view dataset (`metadata.view`) with a pending, empty version 1 and queues a `filter` job.
  Clients therefore wait for `ready_version >= version` as for any write. The job's matches
  become version 2, even when there are none, and fold. A view never folds before its job
  completes. A view whose job failed answers GET and reads with 409 `dataset_filter_failed`,
  and the same filter again re-queues it. The job runs DuckDB over the source version's
  plan: filters on merged columns, then an optional deterministic `sample: {size, seed}` (the
  lowest `md5(seed:id)` of the matches). It writes the matches as the view's ingest parts, which
  fold like any version. The route waits, bounded by the push wait, for the view to be readable,
  so SDKs see the view as before. The same filter on the same version returns the same view.
- **`POST /v1/datasets/{name}/exports`** (`format: jsonl | parquet`, default `jsonl`) queues an
  `export` job. It writes gzip JSONL files (one record per line, as `GET /records` returns them)
  or Parquet files (the segment columns without `seq` and `kind`), at most 4M rows each.
  `GET /v1/datasets/{name}/exports/{id}` returns its status and, once completed, presigned
  download URLs valid for an hour.
- **SDKs and CLI.** Every SDK's filter takes `sample`/`seed` and returns the view once it is
  ready; an import's wait also waits for its version to be ready. `datasets.download(name,
  path, format=jsonl|parquet, version=)` (Go `Datasets.Download`, Rust `datasets().download`,
  CLI `grad datasets download NAME [-o PATH] [--format] [--version]`) creates an export, polls
  it, and writes one file (JSONL gunzipped unless the path ends in `.gz`), or a directory of
  `part-NNNNN.parquet` files for a Parquet export of several files.
- **Eval plans** count tasks on a sample of at most 100k records and scale the counts by the
  version's `record_count`.
- **Training guard.** The trainer copies a version locally: its stored size, plus the
  downloaded files at the peak. The run planner refuses a version past
  `GRAD_TRAIN_MAX_DATASET_GB` of stored size (`422 dataset_too_large_for_training`) and points
  at a filtered or sampled view.

## Settings

| Variable | Default | What it does |
| --- | --- | --- |
| `GRAD_DATASET_PUSH_WAIT_SECONDS` | `30` | How long a push (or a new filter view) waits for its fold before returning the version as pending. |
| `GRAD_DATASET_READ_WAIT_SECONDS` | `10` | How long a default-version read of a small dataset (no base) waits for a fold already in flight. |
| `GRAD_DATASET_FOLD_INTERVAL_SECONDS` | `120` | A split dataset (a base of 4M rows or more) folds at most this often. |
| `GRAD_DATASET_FOLD_MAX_ROWS` / `GRAD_DATASET_FOLD_MAX_PARTS` | `16000000` / `10000` | The most pending rows (or the base's size, if larger) and parts one fold takes (whole versions, at least one). A larger backlog folds in chunks, each making a version readable. |
| `GRAD_DATASET_FOLD_MAX_CHUNK_ROWS` | `128000000` | The most pending rows any one fold takes, however big the base: its worker holds them on disk (~450 bytes a row). |
| `GRAD_DATASET_BASE_MIN_ROWS` | `100000` | Delta rows past which a dataset without a base gets one (one bucket). |
| `GRAD_DATASET_MAJOR_FOLD_RATIO` / `GRAD_DATASET_MAJOR_FOLD_ROWS` | `0.1` / `20000000` | A major fold runs when the delta's rows pass the smaller of this fraction of the base and this count. |
| `GRAD_TRAIN_MAX_DATASET_GB` | `200` | The largest stored version a run may train on. |
| `GRAD_IMPORT_PART_RECORDS` / `GRAD_IMPORT_PART_BYTES` | `1000000` / 128 MiB | An import's part size (per-row path). |
| `GRAD_IMPORT_BULK_MIN_BYTES` | 256 MiB | The smallest JSONL upload the bulk path takes. |
| `GRAD_IMPORT_BULK_CHUNK_BYTES` | 64 MiB | A bulk chunk (one part): at most this and 1/16, or one record of up to 256 MiB if that is larger. A pool process peaks at about 12× this for trace-shaped records; a chunk that is one larger record is encoded with no other chunk in flight. |
| `GRAD_IMPORT_PROCESSES` | the container's CPU quota − 1, at most 8, within half its free memory (cgroup limits, not the host's) | Bulk import processes per job; 1 means the per-row path. |
| `GRAD_DUCKDB_MEMORY_LIMIT`, `GRAD_DUCKDB_THREADS` | 40% of the container's memory (at most 4 GB), its CPU quota | Worker-side DuckDB limits (folds, filters, exports, the trainer's merge). Measured at 800 MB and 2 threads (the Helm import pool's 2 Gi / 2 CPUs): a 2M-row fold peaks at 1.3 GB RSS, and reading a 1M-row base plus a 200k delta runs at 27.6k rows/s. |
| `GRAD_DUCKDB_SORT_CHUNK_ROWS` | `250000` | The most rows one ordered write or read sorts at a time. |
| `GRAD_DATASET_PARTITION_THREADS` | the CPU quota, at most 8, within a quarter of free memory | Threads of a fold's partition pass. Each reads ~8 MB batches (sized from the input's row groups) and holds about 100 MB plus 3 MB per bucket: one thread for a 64-bucket fold in a 2 GiB worker. |

## Consumers

- **Trainer** (recipes, `MergedDataset`, Trainer API): reads through `MergedDataset.from_plan`.
  Only split keys stay in memory. The run planner refuses a dataset whose merged size won't
  fit the worker's disk unless the run sets a limit (PR 3).
- **Eval worker** (evals, `dataset.score`, router labelling, distillation teacher answers):
  reads the plan with range reads and makes tasks as it goes.
- **Writes back** (`dataset.score`, eval score updates, router labels, failures written into a
  dataset): ingest parts written by the API's Parquet writer and appended as a version.
- **Imports and syncs** (`grad_trainer/parts.py`): `PartWriter` buffers compact rows and writes
  zstd parts. Each record is checked against the record schema by a compiled check
  (`schema_check.py`, held equal to `jsonschema` by a differential test); `jsonschema` only
  explains rejects. Grad-native score updates (`metadata.score_update`, an `id`, `scores`)
  import as update rows.
- **Bulk imports** (`grad_trainer/bulk_import.py`): an uploaded JSONL file (plain or gzip) of
  at least `GRAD_IMPORT_BULK_MIN_BYTES` is read in line-aligned chunks. A pool of
  `GRAD_IMPORT_PROCESSES` spawned processes turns each chunk into one part, running the per-row
  path's code. Parts upload in file order, and at most `processes + 1` chunks are in flight.
- **Record size** (`grad_trainer/sources.py`): both paths read a JSONL file a line at a time
  and hold at most 256 MiB of one line (`MAX_RECORD_BYTES`, not counting the line ending):
  the most a staged push takes uncompressed, so a line a push accepts also imports. A longer
  line is skipped to its newline in 1 MiB reads and reported as a dropped row, so a JSONL file
  with no newlines can't fill the worker's memory. A bulk chunk closes before a line that
  would take it more than 1/16 past its size, and after a dropped line, so a chunk is at most
  its size and 1/16, or one record if that is larger; such a one-record chunk is encoded
  alone. The per-row path emits a batch after 500 records or 64 MiB of lines, whichever
  comes first, so large records don't wait in memory for 500 of them; the parts it writes
  don't depend on where a batch ends. A staged Langfuse export fails on a row
  over the limit instead of skipping it, because its manifest counts every row. The limit
  covers JSONL only: a JSON array (a file that starts with `[`, or `format: json`) is still
  parsed whole, and Parquet is read in batches of 1,024 rows, with no limit on the size of a
  row.

## Migration

There are no production training users, so JSONL parts are replaced outright and no reader
keeps a JSONL path.

- Migration `0028` adds the columns and tables above, marks every existing part `jsonl`, and
  inserts every existing version as `pending`.
- A maintenance step (`convert_dataset_parts`, leader-locked, 20 parts per tick) converts each
  legacy part 1:1 into a Parquet ingest part: same records, same order, deterministic ids for
  id-less records. The fold step then folds the versions. A legacy part whose object is already
  missing (its records were unreadable, a 410) becomes an empty part with a warning, so the
  rest of its dataset reads. A malformed line is dropped with a warning, and a part that can't
  be read at all (corrupt gzip) is logged and retried later without blocking other parts.
- **Older versions are not kept.** The first fold of a migrated dataset makes its head ready,
  and the versions before it become `superseded` (409 `dataset_version_superseded`). They were
  never folded on their own, and v1 doesn't fold versions one at a time. Runs and evals that
  pinned an older version keep their results, but their inputs can't be re-read. The same is
  true of any version a coalesced fold skips (`superseded` exists so a reader gets that 409
  instead of waiting forever). A push whose version a later fold covered returns a
  `ready_version` that contains its write.
- **Prod** (a few test datasets) converts on the first maintenance ticks after deploy. This
  agent has no prod access, so the deployer checks the `converted a legacy dataset part` log
  lines.

## Failure modes

| Failure | Effect | Recovery |
| --- | --- | --- |
| Fold worker dies mid-fold | The version stays pending. | Lease expiry requeues the job, and the next attempt redoes it; content-addressed uploads make re-uploads no-ops. The commit is one transaction. |
| Folds fall behind (a stuck pool) | New versions stay pending; reads serve the last ready version. | `grad_dataset_unfolded_age_seconds` alerts. Nothing reads unmerged data. |
| A stale fold (another fold won) | Nothing. | The commit only applies while the version is pending. |
| Object missing | Reads of that file fail. | `410 dataset_part_missing`. A fold that can't read an input fails, leaving the catalog unchanged. |
| Concurrent pushes waiting for folds | Each push frees its body slot before waiting and polls one row. | Fold claims are never queued behind waiting pushes (tested). |
| DuckDB memory on a big bucket | Fold fails. | `memory_limit` plus spill to the job dir; one bucket per query. |

For a fold marked `Invalid dataset input`, verify the job workspace and dataset
against the catalog. Check the original object owner and digest against a trusted
manifest or backup. Have the catalog owner restore only verified references for
that workspace. If provenance is unclear, reingest from a verified source into a
new dataset. Never relabel a foreign object or disable key checks. Recovery
retries pending versions automatically with a per-workspace, per-dataset backoff
of one minute, doubling up to an hour. Each failed retry adds a job until
the reference is repaired.

A fold job holds the unique active slot for its dataset. Claims reject a
workspace mismatch before planning. Recovery also retires a mismatched job
after ten minutes unclaimed and any active lease expires. A URL refresh
rejects invalid input without closing the lease. At completion a changed
plan can appear as a result mismatch. Check ownership in all three cases.

Exports from both the original worker and the server store files under
`ws/{encoded workspace}/jobs/{job ID}/{successful attempt}/{SHA-256}`.
Keep that exact attempt when restoring an export from backup.

## Not in v1 (future work)

- **Retention.** Every ready version stays readable, so storage grows with ingest parts,
  deltas and older bases. A retention policy for unpinned old versions of source-synced
  datasets is future work; the scale report measures the storage amplification.
- **Fan-out.** A broad dataset job could be split into bucket ranges across workers. Buckets
  are independent, so this needs no format change. v1 runs one job per op.

## Why not…

- **Lance.** It is fast at random access and vectors, but DuckDB reads it only through an
  extension and there is no JS reader for the API.
- **Iceberg / Delta.** Both bring a second catalog beside PostgreSQL, which must stay the
  source of truth for versions, pins and idempotency. Their JS writers are immature. What v1
  needs from them (snapshots, compaction) is two tables and one fold job here. The files are
  plain Parquet, so migrating to Iceberg later stays possible.
- **JSONL plus stats.** Statistics would prune time ranges, but every filter, merge and count
  would still parse whole parts as JSON (about 100 MB/s per core), every reader would pay it,
  and column pruning (read `scores`, not `messages`) is most of the win at a billion rows.

## Where single-node DuckDB stops

Single-node DuckDB is comfortable for narrow scans of tens of billions of rows (filters reading
`ts` and `scores`) and for folds of a few billion rows per job. It stops being enough when a
broad job reads hundreds of GB of payload (a full export or a first split of more than about
5B records), or when per-minute syncs across thousands of datasets saturate the CPU pool.
Bucket-range fan-out addresses the first. The scale report replaces these estimates with
measurements at 100M and 1B rows.
