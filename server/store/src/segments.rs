//! Interoperability with the trainer's grad.dataset/2 Parquet segments. Keep
//! multiplicity until after ingestion ordering: updates may precede content.
use crate::{blobs::hash, StoreError};
use arrow_array::{
    builder::{Float64Builder, ListBuilder, MapBuilder, StringBuilder},
    ArrayRef, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray, UInt64Array,
};
use md5::{Digest, Md5};
use parquet::{
    arrow::ArrowWriter,
    basic::Compression,
    file::{
        properties::WriterProperties,
        reader::{FileReader, SerializedFileReader},
    },
};
use serde_json::{json, Map, Value};
use std::{collections::HashMap, sync::Arc};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

type Result<T> = std::result::Result<T, StoreError>;
fn bad<E>(_: E) -> StoreError {
    StoreError::InvalidRecord
}

pub async fn decode(bytes: Vec<u8>) -> Result<Vec<Value>> {
    tokio::task::spawn_blocking(move || parquet_rows(bytes))
        .await
        .map_err(bad)?
}

/// Folded files are already in the worker's traversal order. Only raw
/// ingest segments need reordering by their original arrival sequence.
pub async fn decode_fold_segment(bytes: Vec<u8>) -> Result<Vec<Value>> {
    tokio::task::spawn_blocking(move || decode_rows(bytes, false, &mut None))
        .await
        .map_err(bad)?
}

pub fn parquet_rows(bytes: Vec<u8>) -> Result<Vec<Value>> {
    decode_rows(bytes, true, &mut None)
}

pub(crate) async fn preview_jsonl(
    bytes: Vec<u8>,
    remaining: usize,
    expected_digest: Option<String>,
) -> Result<(Vec<Value>, usize)> {
    tokio::task::spawn_blocking(move || {
        use std::io::Read;
        let mut raw = Vec::new();
        flate2::read::MultiGzDecoder::new(bytes.as_slice())
            .take(remaining as u64 + 1)
            .read_to_end(&mut raw)
            .map_err(|_| StoreError::InvalidPart)?;
        let left = remaining
            .checked_sub(raw.len())
            .ok_or(StoreError::PreviewTooLarge)?;
        if expected_digest.is_some_and(|digest| digest != hash(&raw)) {
            return Err(StoreError::InvalidPart);
        }
        let rows = serde_json::Deserializer::from_slice(&raw)
            .into_iter::<Value>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| StoreError::InvalidPart)?;
        Ok((rows, left))
    })
    .await
    .map_err(|_| StoreError::Storage)?
}

pub(crate) async fn preview_rows(bytes: Vec<u8>, remaining: usize) -> Result<(Vec<Value>, usize)> {
    tokio::task::spawn_blocking(move || {
        let mut budget = Some(remaining);
        let rows = decode_rows(bytes, true, &mut budget).map_err(|error| match error {
            StoreError::InvalidRecord => StoreError::InvalidPart,
            other => other,
        })?;
        Ok((rows, budget.unwrap_or_default()))
    })
    .await
    .map_err(bad)?
}

fn decode_rows(
    bytes: Vec<u8>,
    arrival_order: bool,
    budget: &mut Option<usize>,
) -> Result<Vec<Value>> {
    let file = SerializedFileReader::new(bytes::Bytes::from(bytes)).map_err(bad)?;
    decode_file(&file, arrival_order, budget, None)
}

pub(crate) fn bucket_for_id(id: &str, bits: u64) -> u64 {
    if bits == 0 {
        return 0;
    }
    let hash = Md5::digest(id.as_bytes());
    u64::from_be_bytes(hash[..8].try_into().expect("MD5 prefix")) >> (64 - bits)
}

pub(crate) async fn matching_records(
    objects: &crate::Objects,
    key: &str,
    ids: &std::collections::BTreeSet<&str>,
    arrival_order: bool,
    remaining: usize,
) -> Result<(Vec<Value>, usize)> {
    use futures_util::TryStreamExt;
    use tokio::io::AsyncWriteExt;
    let stream = objects.stream(key).await?;
    tokio::pin!(stream);
    let mut file = tokio::fs::File::from_std(tempfile::tempfile()?);
    while let Some(chunk) = stream.try_next().await.map_err(|_| StoreError::Storage)? {
        file.write_all(&chunk).await?;
    }
    file.flush().await?;
    let file = file.into_std().await;
    let wanted = ids.iter().map(|id| id.to_string()).collect();
    tokio::task::spawn_blocking(move || {
        let file = SerializedFileReader::new(file).map_err(bad)?;
        let mut budget = Some(remaining);
        let rows = decode_file(&file, arrival_order, &mut budget, Some(&wanted))?;
        Ok((rows, budget.unwrap_or_default()))
    })
    .await
    .map_err(bad)?
}

fn decode_file(
    file: &dyn FileReader,
    arrival_order: bool,
    budget: &mut Option<usize>,
    wanted: Option<&std::collections::BTreeSet<String>>,
) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for row in file.get_row_iter(None).map_err(bad)? {
        let row = row.map_err(bad)?.to_json_value();
        if wanted.is_some_and(|ids| !row["id"].as_str().is_some_and(|id| ids.contains(id))) {
            continue;
        }
        // Dictionary-encoded payloads can expand far beyond the file size.
        // Charge every occurrence before retaining its parsed JSON tree.
        if let Some(left) = budget {
            *left = left
                .checked_sub(serde_json::to_vec(&row).map_err(bad)?.len())
                .ok_or(StoreError::PreviewTooLarge)?;
        }
        if row.get("id_hash").is_none() || row.get("payload").is_none() {
            rows.push((rows.len() as i64, row));
            continue;
        }
        let mut record: Value = match row["payload"].as_str() {
            Some(s) => serde_json::from_str(s).map_err(bad)?,
            None => json!({}),
        };
        if !record.is_object() || !row["id"].is_string() {
            return Err(StoreError::InvalidRecord);
        }
        record["id"] = row["id"].clone();
        if !row["scores"].is_null() {
            record["scores"] = row["scores"].clone();
        }
        if let Some(output) = row["expected_output"].as_str() {
            record["expected_output"] = serde_json::from_str(output).map_err(bad)?;
        }
        let mut metadata = Map::new();
        if let Some(entries) = row["metadata"].as_object() {
            for (k, v) in entries {
                metadata.insert(
                    k.clone(),
                    serde_json::from_str(v.as_str().ok_or(StoreError::InvalidRecord)?)
                        .map_err(bad)?,
                );
            }
        }
        if row["kind"] == "update" {
            metadata.insert("score_update".into(), true.into());
        }
        if let Some(filter) = row["score_filter"].as_str() {
            metadata.insert(
                "score_filter".into(),
                serde_json::from_str(filter).map_err(bad)?,
            );
        }
        if !metadata.is_empty() || row["metadata"].is_object() {
            record["metadata"] = Value::Object(metadata);
        }
        rows.push((row["seq"].as_i64().unwrap_or(rows.len() as i64), record));
    }
    if arrival_order {
        rows.sort_by_key(|r| r.0);
    }
    Ok(rows.into_iter().map(|(_, record)| record).collect())
}

pub(crate) fn admitted(row: &Value) -> bool {
    let f = &row["metadata"]["score_filter"];
    if f["provider_pending"] == true {
        return false;
    }
    let empty = Map::new();
    let scores = row["scores"].as_object().unwrap_or(&empty);
    if f["has_feedback"] == true && scores.is_empty() && row["expected_output"].is_null() {
        return false;
    }
    match &f["min_score"] {
        Value::Number(n) => !scores.is_empty() && scores.values().all(|v| v.as_f64() >= n.as_f64()),
        Value::Object(mins) => mins
            .iter()
            .all(|(k, n)| n.is_number() && scores.get(k).and_then(Value::as_f64) >= n.as_f64()),
        _ => true,
    }
}

fn visible(mut row: Value) -> Option<Value> {
    if !admitted(&row) || row["metadata"]["score_update"] == true {
        return None;
    }
    if let Some(m) = row.get_mut("metadata").and_then(Value::as_object_mut) {
        for k in [
            "score_update",
            "score_filter",
            "dataset_reset",
            "_grad_provider_revisions",
            "_grad_provider_project",
            "_grad_source_id",
            "_grad_source_filter",
        ] {
            m.remove(k);
        }
    }
    Some(row)
}

/// Apply score updates and hide internal source fields for a versioned snapshot.
pub fn merge(rows: Vec<Value>) -> Vec<Value> {
    merge_for_source(rows)
        .into_iter()
        .filter_map(visible)
        .collect()
}

/// One bucket's delta contains at most one row per ID. Content replaces a
/// base row entirely. Score updates overlay a base row without moving it.
#[derive(Default)]
pub struct FoldOverlay {
    delta: Vec<Value>,
    positions: HashMap<String, usize>,
}

impl FoldOverlay {
    pub fn new(delta: Vec<Value>) -> Result<Self> {
        let mut positions = HashMap::with_capacity(delta.len());
        for (i, row) in delta.iter().enumerate() {
            let id = row["id"].as_str().ok_or(StoreError::InvalidRecord)?;
            if positions.insert(id.to_owned(), i).is_some() {
                return Err(StoreError::InvalidRecord);
            }
        }
        Ok(Self { delta, positions })
    }

    pub fn base(&self, mut row: Value) -> Option<Value> {
        if let Some(index) = self.positions.get(row["id"].as_str()?) {
            let later = &self.delta[*index];
            if later["metadata"]["score_update"] != true {
                return None;
            }
            if let Some(scores) = later["scores"].as_object() {
                if let Some(prior) = row["scores"].as_object_mut() {
                    prior.extend(scores.clone());
                } else {
                    row["scores"] = later["scores"].clone();
                }
            }
            if !later["expected_output"].is_null() {
                row["expected_output"] = later["expected_output"].clone();
            }
        }
        visible(row)
    }

    pub fn remaining(self) -> impl Iterator<Item = Value> {
        self.delta.into_iter().filter_map(visible)
    }
}

// The source reconciler needs hidden rows and provider revision information.
// Public reads filter them only after merging deltas and score updates.
pub(crate) fn merge_for_source(rows: Vec<Value>) -> Vec<Value> {
    let mut by_id = HashMap::<String, (usize, Value)>::new();
    for (index, mut row) in rows.into_iter().enumerate() {
        if !row.is_object() {
            continue;
        }
        let id = row["id"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("rec_{}", &hash(format!("{index}:{row}"))[..16]));
        let (position, old) = by_id.entry(id.clone()).or_insert((usize::MAX, json!({})));
        let mut scores = old.get_mut("scores").map(Value::take).unwrap_or_default();
        if let Some(delta) = row.get_mut("scores").and_then(Value::as_object_mut) {
            if !scores.is_object() {
                scores = json!({});
            }
            if let Some(map) = scores.as_object_mut() {
                map.append(delta);
            }
        }
        if row["expected_output"].is_null() && !old["expected_output"].is_null() {
            row["expected_output"] = old["expected_output"].take();
        }
        if row["metadata"]["score_update"] == true {
            if !row["expected_output"].is_null() {
                old["expected_output"] = row["expected_output"].take();
            }
        } else {
            *position = index;
            row["id"] = id.into();
            *old = row;
        }
        if scores.is_object() {
            old["scores"] = scores;
        }
    }
    let mut rows: Vec<_> = by_id
        .into_values()
        .filter(|(i, _)| *i != usize::MAX)
        .collect();
    rows.sort_unstable_by_key(|r| r.0);
    rows.into_iter().map(|(_, row)| row).collect()
}

pub(crate) fn columns(records: &[Value], export: bool) -> Result<RecordBatch> {
    columns_at(records, export, 0)
}

fn columns_at(records: &[Value], export: bool, offset: i64) -> Result<RecordBatch> {
    let mut ids = StringBuilder::new();
    let mut hashes = Vec::new();
    let mut ts = Vec::new();
    let mut tags = ListBuilder::new(StringBuilder::new());
    let mut scores = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    let mut metadata = MapBuilder::new(None, StringBuilder::new(), StringBuilder::new());
    let mut filters = StringBuilder::new();
    let mut expected = StringBuilder::new();
    let mut payloads = StringBuilder::new();
    for record in records {
        let id = record["id"].as_str().ok_or(StoreError::InvalidRecord)?;
        ids.append_value(id);
        hashes.push(u64::from_be_bytes(
            Md5::digest(id.as_bytes())[..8].try_into().map_err(bad)?,
        ));
        ts.push(
            record["timestamp"]
                .as_str()
                .and_then(|v| OffsetDateTime::parse(v, &Rfc3339).ok())
                .map(|v| (v.unix_timestamp_nanos() / 1000) as i64),
        );
        let m = &record["metadata"];
        if let Some(values) = m["tags"]
            .as_array()
            .filter(|a| a.iter().all(Value::is_string))
        {
            for v in values {
                tags.values().append_option(v.as_str());
            }
            tags.append(true);
        } else {
            tags.append(false);
        }
        if let Some(map) = record["scores"].as_object() {
            for (k, v) in map {
                scores.keys().append_value(k);
                scores
                    .values()
                    .append_value(v.as_f64().ok_or(StoreError::InvalidRecord)?);
            }
        }
        scores.append(record["scores"].is_object()).map_err(bad)?;
        if let Some(map) = m.as_object() {
            for (k, v) in map {
                if !matches!(
                    k.as_str(),
                    "score_filter" | "score_update" | "dataset_reset"
                ) {
                    metadata.keys().append_value(k);
                    metadata.values().append_value(v.to_string());
                }
            }
        }
        metadata.append(m.is_object()).map_err(bad)?;
        filters.append_option(m.get("score_filter").map(Value::to_string));
        expected.append_option(record.get("expected_output").map(Value::to_string));
        let mut payload = record.as_object().ok_or(StoreError::InvalidRecord)?.clone();
        for key in ["id", "scores", "expected_output", "metadata"] {
            payload.remove(key);
        }
        payloads.append_option((!payload.is_empty()).then(|| Value::Object(payload).to_string()));
    }
    let mut cols: Vec<(&str, ArrayRef, bool)> = vec![
        ("id", Arc::new(ids.finish()), false),
        ("id_hash", Arc::new(UInt64Array::from(hashes)), false),
    ];
    if !export {
        cols.push((
            "seq",
            Arc::new(Int64Array::from_iter_values(
                offset..offset + records.len() as i64,
            )),
            false,
        ));
        cols.push((
            "kind",
            Arc::new(StringArray::from_iter_values(records.iter().map(|r| {
                if r["metadata"]["score_update"] == true {
                    "update"
                } else {
                    "record"
                }
            }))),
            false,
        ));
    }
    cols.push((
        "ts",
        Arc::new(TimestampMicrosecondArray::from(ts).with_timezone("UTC")),
        true,
    ));
    for field in ["session_id", "source"] {
        cols.push((
            field,
            Arc::new(StringArray::from_iter(
                records.iter().map(|r| r[field].as_str()),
            )),
            true,
        ));
    }
    cols.push(("tags", Arc::new(tags.finish()), true));
    cols.push(("scores", Arc::new(scores.finish()), true));
    cols.push(("metadata", Arc::new(metadata.finish()), true));
    cols.push(("score_filter", Arc::new(filters.finish()), true));
    cols.push(("expected_output", Arc::new(expected.finish()), true));
    cols.push(("payload", Arc::new(payloads.finish()), true));
    let batch = RecordBatch::try_from_iter_with_nullable(cols).map_err(bad)?;
    let mut schema = batch.schema().as_ref().clone();
    schema
        .metadata
        .insert("grad.format".into(), "grad.dataset/2".into());
    batch.with_schema(Arc::new(schema)).map_err(bad)
}

const BATCH_ROWS: usize = 16_384;

pub(crate) fn encode(records: &[Value], export: bool) -> Result<Vec<u8>> {
    encode_batches(records, |rows, offset| columns_at(rows, export, offset))
}

// A URL refresh can rebuild a plan signed by an older replica. Preserve the
// per-batch numbering of these base files, consumed in physical row order.
pub(crate) fn encode_snapshot(records: &[Value]) -> Result<Vec<u8>> {
    encode_batches(records, |rows, _| columns(rows, false))
}

fn encode_batches(
    records: &[Value],
    batch: impl Fn(&[Value], i64) -> Result<RecordBatch>,
) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let mut chunks = records.chunks(BATCH_ROWS);
    let first = batch(chunks.next().unwrap_or_default(), 0)?;
    let mut writer = ArrowWriter::try_new(&mut buf, first.schema(), Some(props)).map_err(bad)?;
    writer.write(&first).map_err(bad)?;
    let mut offset = first.num_rows() as i64;
    for chunk in chunks {
        writer.write(&batch(chunk, offset)?).map_err(bad)?;
        offset += chunk.len() as i64;
    }
    writer.close().map_err(bad)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn legacy_preview_counts_all_gzip_members_and_checks_the_raw_digest() {
        fn gzip(raw: &[u8]) -> Vec<u8> {
            use std::io::Write;
            let mut writer = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            writer.write_all(raw).unwrap();
            writer.finish().unwrap()
        }
        let first = b"{\"id\":1}\n";
        let second = b"{\"id\":2}\n";
        let bytes = [gzip(first), gzip(second)].concat();
        let raw = [first.as_slice(), second.as_slice()].concat();
        let (rows, left) = preview_jsonl(bytes.clone(), raw.len() + 1, Some(hash(&raw)))
            .await
            .unwrap();
        assert_eq!(rows, [json!({"id":1}), json!({"id":2})]);
        assert_eq!(left, 1);
        assert!(matches!(
            preview_jsonl(bytes.clone(), raw.len() - 1, None).await,
            Err(StoreError::PreviewTooLarge)
        ));
        assert!(matches!(
            preview_jsonl(bytes, raw.len(), Some(hash(first))).await,
            Err(StoreError::InvalidPart)
        ));
        assert!(matches!(
            preview_jsonl(gzip(b"{"), 1, None).await,
            Err(StoreError::InvalidPart)
        ));
    }

    #[test]
    fn trainer_and_store_read_each_others_parquet() {
        let Some(python) = std::env::var_os("GRAD_TEST_PYTHON") else {
            return;
        };
        let tmp = tempfile::tempdir().unwrap();
        let data = vec![
            json!({"id":"r","prompt":"Hello","completion":"Hi","metadata":{"tags":["a"],"more":{"k":2}},"scores":{"a":1.0}}),
        ];
        let path = tmp.path().join("input.parquet");
        std::fs::write(&path, encode(&data, false).unwrap()).unwrap();
        let output = tmp.path().join("output.parquet");
        let result=std::process::Command::new(python)
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"),"/../trainer"))
            .arg("-c").arg(r#"import sys, json
from pathlib import Path
from grad_trainer import segments
records=segments.read_records(sys.argv[1])
assert records==json.loads(sys.argv[3])
segments.write_table(segments.rows_table([segments.record_to_row(r,n) for n,r in enumerate(records)]),Path(sys.argv[2]),sorted_by_hash=False)"#)
            .arg(path).arg(&output).arg(json!(data).to_string()).status().unwrap();
        assert!(result.success());
        assert_eq!(parquet_rows(std::fs::read(output).unwrap()).unwrap(), data);
    }

    #[test]
    fn new_parts_keep_arrival_order_and_published_parts_keep_their_task_indexes() {
        let rows: Vec<_> = (0..16_385).map(|id| json!({"id":id.to_string()})).collect();
        let current = encode(&rows, false).unwrap();
        let file = SerializedFileReader::new(bytes::Bytes::from(current.clone())).unwrap();
        let last = file
            .get_row_iter(None)
            .unwrap()
            .last()
            .unwrap()
            .unwrap()
            .to_json_value();
        assert_eq!(last["seq"], BATCH_ROWS);
        assert_eq!(parquet_rows(current).unwrap(), rows);

        let mut old = Vec::new();
        let first = columns(&rows[..BATCH_ROWS], false).unwrap();
        let mut writer = ArrowWriter::try_new(&mut old, first.schema(), None).unwrap();
        writer.write(&first).unwrap();
        writer
            .write(&columns(&rows[BATCH_ROWS..], false).unwrap())
            .unwrap();
        writer.close().unwrap();
        // Old parts restart seq at zero per batch. Published cursors and
        // evaluation progress already index the stable sort by that column.
        let legacy = parquet_rows(old).unwrap();
        assert_eq!(legacy[0], rows[0]);
        assert_eq!(legacy[1], rows[BATCH_ROWS]);
        assert_eq!(legacy[2..], rows[1..BATCH_ROWS]);
    }

    #[tokio::test]
    async fn parquet_round_trip_keeps_nested_values_and_updates() {
        let records = vec![
            json!({"id":"a","prompt":"ok","metadata":{"x":[1,2],"tags":["a"]},"scores":{"a":1.0}}),
            json!({"id":"b","completion":"x"}),
            json!({"id":"a","metadata":{"score_update":true},"scores":{"b":2.0}}),
        ];
        let decoded = decode(encode(&records, false).unwrap()).await.unwrap();
        assert_eq!(decoded, records);
        let merged = merge(decoded);
        assert_eq!(merged[0]["scores"], json!({"a":1.0,"b":2.0}));
        assert_eq!(
            decode(encode(&merged, true).unwrap()).await.unwrap(),
            merged
        );
    }
}
