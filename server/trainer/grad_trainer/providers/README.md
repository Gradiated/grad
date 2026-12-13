# Source providers

A provider adapter fetches native objects and maps them to Grad records. `PROVIDERS` in
`__init__.py` also defines the detection order for file imports. The provider HTTP client
applies per-provider request pacing, retry, response size, and egress limits. Credentials
are resolved when the worker claims a source sync.

## Sync rules

- Time-ordered sources read up to an exclusive upper bound fixed at the start of the batch:
  the repair range's `to`, otherwise now minus `GRAD_SOURCES_SETTLE_SECONDS` (10 minutes),
  because providers expose writes late. They periodically reread a recent range for objects
  that became readable after their first pass. Repair ranges use the same merge and keep the
  forward checkpoint. A full rescan reads the available history and keeps existing objects
  absent from the response.
- Every reread applies the source's current filters and `sample_rate`. A record of this
  source that no longer matches its content filters, score rule, or sample is written as a
  hidden snapshot (`provider_pending` with `provider_excluded`), not deleted. It keeps its
  raw objects and Grad-written feedback, so a later revision or policy can show it again,
  and then it counts as new. Records the provider no longer returns are kept as they are.
  A record another source shows keeps that source's rule; one it hides follows this
  source's. A changed filter or sample rate remaps the stored records of this source as
  syncs meet them again. A full rescan sends only provider-specific filters (such as
  LangSmith's `filter`) to the API, so it rereads the traces the common filters now
  exclude and hides them.
- A trace that fails a content filter is stored hidden only when it is stored already or a
  filtered field is still missing, such as a Langfuse root whose generation carries the
  model. With a model filter, that stores most roots of the project as hidden raw objects.
  A definite mismatch is not stored.
- When a provider expires a saved page cursor, the batch restarts from its lower bound. If
  the restart can't get past the pages read before, the sync stops continuing on its own
  and reports it; the next sync resumes from the newest cursor.
- Braintrust and Gradiated Cloud use provider change cursors. Langfuse observation queries
  use `startTime` and scores use `timestamp`. Their `updatedAt` values order revisions of
  each native ID. A pagination cursor belongs to the bounds that produced it.
- `MergeSync` stages objects in a bounded scratch spool and probes the pinned dataset for
  their IDs and revisions. It reads a full record only to apply a changed object and emits
  Parquet deltas for changed records. A successful publish commits those deltas and their
  checkpoint together. Missing provider objects never delete dataset records.
- Stable sampling happens on the trace key. The record cap applies to newly visible rows.
  A capped record is stored hidden with its feedback, and its ID is kept in the checkpoint
  (`capped_ids`, at most 10,000). The next sync retries those IDs first, within its byte
  budget, so a record the cap held back is admitted later without new provider data.
  Feedback can wait on a trace or on a score filter until the row becomes visible. Sync
  counters distinguish fetched objects, new and updated rows, filtered or deferred rows,
  sampling, caps, and errors.

## Mapping

Implement `auth_headers`, `fetch_traces`, and `to_record`. When feedback is separate,
implement `fetch_scores` and `to_score_update`. Adapt `trace_id`, `score_trace_id`,
`object_time`, `object_project`, or `object_revision` when the provider uses different
fields. Use `Page.resume` and `cursor_watermark` for a provider change feed. The generic
adapter stores original payloads in the versioned `raw` field. Raw observations and scores
carry their original IDs. Per-project identity includes the provider, endpoint, native
project, and trace. A Langfuse object without its project takes the key's project (`GET
/api/public/projects`, read at most once per sync; the sync fails if it can't be read),
which is also the project a blob export's key names. `map_stored` reapplies the mapper to
raw and keeps the Grad record ID.

Map messages, session ID, and supported metadata through the common helpers in
`records.py`. Apply provider-supported filters before fetching and the common filters on
the resulting Grad record. Only push a filter to a child-inclusive API if its value is
inherited by children. For example, a Langfuse tag can select the whole trace while an
observation's own metadata may differ from its root.

Langfuse stores application roots, child observations, and attached scores as separate
raw objects. The root supplies the conversation, with a single identifiable generation as
fallback when the root has no messages. Boolean and numeric scores map to `scores`, and
corrections map to `expected_output`. Other score types remain available in raw. Usage and
`cost_usd` on the record describe the generation attributable to the selected model.
`trace_*` metrics sum readable numeric counters across generations. A binary
counter on an unselected generation contributes nothing to that counter's
total. Its other numeric counters still count. When several generations
make attribution ambiguous, the record carries trace totals and each raw generation
holds its own costs.

## Langfuse blob exports

The `manifest` option of `POST /v1/sources/{id}/sync` accepts a completed enriched
Langfuse manifest. Stage its JSON and the nonempty `observations_v2` and `scores` files
through `POST /v1/uploads` with `purpose: "dataset_import"`. Supply the manifest's
original object key and upload ID, then each file's original object key and upload ID in
`files`. The worker resolves the manifest's file keys against those staged uploads. It
supports Parquet and JSONL, including gzip. Importing uses the same mapper and Parquet
merge as the API. Its checkpoint is separate from the forward API checkpoint and records
the file and row reached, so a continuation does not reopen completed files. Export rows
carry fewer fields than the API: an export object of a revision already stored adds its
fields to the stored object instead of replacing it. A sync whose batch stops early
(`has_more`) is continued with the same manifest at once, unless it hit the source's
record cap. A different manifest replaces an unfinished one, and the sync reports the
abandoned manifest. Langfuse blob exports do not contain correction scores, so continue
API reconciliation when you use corrections.

For staged Parquet exports, encode mapped fields as JSON-compatible values.
Grad keeps `image_url` and `input_audio` parts, so use the supported text
representation for their payloads. Raw bytes in those parts, training text,
tool arguments or model labels fail the batch with `invalid_source_manifest`.
The mapper checks inline scores, release, version, environment, tags,
user and session on the selected root. It checks messages
on the selected root and, only if needed,
the generation supplying fallback messages. A later observation may change
which model or usage counters apply. If the batch ends before that can be
determined, the worker stores the incomplete objects with size markers
and keeps any previous mapping visible. The same manifest can continue
without rereading completed files. Each manifest batch keeps its own
pending observations across cap retries and updates by other sources.
A filter miss or invalid replacement clears only the resolving batch's
pending state while preserving the previous mapping. If a later
live API update selects a stored binary field, the worker reports a trace
error, keeps the previous mapping and continues with the other traces.
A selected binary field still unresolved
at the end of the observation stream fails the sync, including on an empty
final page. The checkpoint counts all unresolved traces and keeps up to
100 error locations without their contents. If only traces outside that
sample remain, the error identifies the table without a row number.
The failed batch leaves the last committed checkpoint intact. Correct the
export and stage a new completed manifest under a new key covering the
unfinished window. Unused binary attachments become size markers in the
raw object. Unsupported image blocks are ignored when extracting text.

## Adding an adapter

1. Add the provider to `PROVIDERS` and declare its common and provider-specific filter
   keys in the API contract.
2. Add HTTP and mapping fixtures under `tests/fixtures/providers` and exercise the shared
   contract in `tests/providers/test_contract.py`. Keep provider-specific behavior tests
   in `tests/providers`.
3. Add a public [integration guide](https://gradiated.com/docs/training/integrations/)
   covering credentials, supported filters, and field mapping.
