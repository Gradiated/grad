import type { AsyncBuffer } from "hyparquet";

import type { DatasetReadPlan } from "../contracts.js";
import { ApiError } from "../errors.js";
import type { ReadPlan, SegmentRef } from "../segments/read.js";
import { ObjectNotFoundError, type ObjectStore } from "../storage/types.js";
import type { DatasetFold, DatasetVersion } from "../store/types.js";
import { partMissing } from "./dataset-records.js";

/** A version that is not readable yet (its fold job hasn't run) or never will be. */
export const versionNotReady = (
  version: Pick<DatasetVersion, "version" | "state">,
): ApiError =>
  version.state === "superseded"
    ? new ApiError(
        409,
        "dataset_version_superseded",
        "Dataset version superseded",
        `Version ${version.version} was superseded by a later version before it was folded, so it can't be read; use a later version.`,
      )
    : new ApiError(
        409,
        "dataset_version_pending",
        "Dataset version not ready",
        `Version ${version.version} is still being folded (seconds for a small dataset, a few minutes for a large one); retry shortly, or use the dataset's ready_version.`,
      );

const refsOf = (fold: DatasetFold | null, buckets: number) => {
  const out: SegmentRef[][] = Array.from({ length: buckets }, () => []);
  for (const f of fold?.files ?? []) {
    out[f.bucket]?.push({ key: f.key, bytes: f.bytes, rows: f.rows });
  }

  return out;
};

/**
 * A ready version's read plan (docs/DATASET_STORAGE.md): its base's files
 * per bucket and at most one delta file per bucket. Version 0 is empty.
 */
export const versionPlan = (
  version: Pick<
    DatasetVersion,
    "dataset_id" | "version" | "state" | "base" | "delta"
  >,
): ReadPlan => {
  if (version.version === 0) {
    return {
      key: `${version.dataset_id}@0`,
      bits: 0,
      base: [[]],
      delta: [null],
    };
  }
  if (version.state !== "ready") throw versionNotReady(version);
  const bits = version.base?.bucket_bits ?? version.delta?.bucket_bits ?? 0;
  const buckets = 2 ** bits;

  return {
    key: `${version.base?.id ?? "-"}:${version.delta?.id ?? "-"}`,
    bits,
    base: refsOf(version.base, buckets),
    delta: refsOf(version.delta, buckets).map((files) => files[0] ?? null),
  };
};

/** Range reads of a stored segment (410 when its object is gone). */
export const storeSegment =
  (storage: ObjectStore) =>
  (ref: SegmentRef): AsyncBuffer => ({
    byteLength: ref.bytes,
    slice: async (start: number, end?: number) => {
      try {
        const bytes = await storage.getRange(ref.key, start, end ?? ref.bytes);
        return bytes.buffer.slice(
          bytes.byteOffset,
          bytes.byteOffset + bytes.byteLength,
        ) as ArrayBuffer;
      } catch (error) {
        if (error instanceof ObjectNotFoundError) throw partMissing(ref.key);
        throw error;
      }
    },
  });

/**
 * S3's maximum. A URL signed with temporary credentials (EKS Pod Identity) dies with
 * them sooner: a worker that gets a 403 hands its attempt back for a fresh plan.
 */
const PLAN_URL_SECONDS = 7 * 24 * 3600;

/** Whether a base file can hold a record with `after <= ts < before` (ms; unset: open). */
const overlaps = (
  file: { min_ts: string | null; max_ts: string | null },
  range: { after?: number; before?: number },
): boolean => {
  // Bounds never match a record without a timestamp; a file of only those has no range.
  if (file.min_ts === null || file.max_ts === null) {
    return range.after === undefined && range.before === undefined;
  }
  if (range.after !== undefined && Date.parse(file.max_ts) < range.after) {
    return false;
  }
  if (range.before !== undefined && Date.parse(file.min_ts) >= range.before) {
    return false;
  }
  return true;
};

/**
 * A version's plan for a worker, presigned. `range` (a filter's created_after /
 * created_before, epoch ms) leaves out base files with no record in it: base files
 * are time-sorted, and a reader never needs a base row its delta's records replace
 * (docs/DATASET_STORAGE.md, "Provisional reads").
 */
export const workerPlan = async (
  storage: ObjectStore,
  version: Pick<
    DatasetVersion,
    "dataset_id" | "version" | "state" | "base" | "delta" | "record_count"
  >,
  range: { after?: number; before?: number } = {},
): Promise<DatasetReadPlan> => {
  const pruned =
    version.base && (range.after !== undefined || range.before !== undefined)
      ? {
          ...version,
          base: {
            ...version.base,
            files: version.base.files.filter((f) => overlaps(f, range)),
          },
        }
      : version;
  const plan = versionPlan(pruned);
  const link = async (ref: SegmentRef, bucket: number) => ({
    bucket,
    url: await storage.presignDownload(ref.key, PLAN_URL_SECONDS),
    bytes: ref.bytes,
    rows: ref.rows,
  });

  return {
    format: "grad.dataset/2",
    version: version.version,
    record_count: version.record_count,
    bucket_bits: plan.bits,
    base: (
      await Promise.all(
        plan.base.map((files, bucket) =>
          Promise.all(files.map((f) => link(f, bucket))),
        ),
      )
    ).flat(),
    deltas: (
      await Promise.all(
        plan.delta.map((ref, bucket) => (ref ? link(ref, bucket) : null)),
      )
    ).filter((d) => d !== null),
  };
};
