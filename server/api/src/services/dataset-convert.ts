import { createHash } from "node:crypto";
import { promisify } from "node:util";
import { gunzip as gunzipCb } from "node:zlib";

import type { DatasetRecord } from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { ObjectNotFoundError } from "../storage/types.js";
import { log } from "../telemetry/log.js";
import { writeRecordsPart } from "./dataset-records.js";
import { datasetPartKey } from "./datasets.js";

const gunzip = promisify(gunzipCb);

/** Legacy parts converted per maintenance tick. */
const PARTS_PER_TICK = 20;

/**
 * The one-off migration of legacy gzip JSONL parts to Parquet segments
 * (docs/DATASET_STORAGE.md, "Migration"): each part becomes one segment
 * holding the same records in the same order, so every version keeps its
 * exact record set. Records without an id get a deterministic one; rows
 * before a reset marker are dropped as `writeRecordsPart` does. A part whose
 * object is already gone (its records were unreadable: 410) becomes an empty
 * segment, so the rest of its dataset folds. Returns the parts converted.
 */
/** Failed attempts after which an unreadable legacy part converts as empty. */
const MAX_FAILURES = 3;

export const convertLegacyParts = async (
  deps: Pick<AppDependencies, "store" | "storage">,
  limit = PARTS_PER_TICK,
): Promise<number> => {
  const { store, storage } = deps;
  const legacy = await store.datasets.listLegacyParts(limit);
  const asEmpty = async (old: (typeof legacy)[number], why: string) => {
    // Its records can't be read: the part becomes an empty segment so the
    // dataset's other parts fold and read again.
    log("warn", why, { dataset_id: old.dataset_id, key: old.key });
    await store.datasets.convertPart(
      old.key,
      await writeRecordsPart(
        storage,
        (sha) => datasetPartKey(old.workspace_id, old.dataset_id, sha),
        [],
      ),
    );
  };
  for (const old of legacy) {
    if (old.failures >= MAX_FAILURES) {
      await asEmpty(
        old,
        `legacy dataset part failed to convert ${old.failures} times; converted as empty`,
      );
      continue;
    }
    let compressed: Uint8Array;
    try {
      compressed = await storage.get(old.key);
    } catch (error) {
      if (!(error instanceof ObjectNotFoundError)) throw error;
      // Its records were already unreadable (410).
      await asEmpty(old, "legacy dataset part missing; converted as empty");
      continue;
    }
    try {
      const lines = (await gunzip(compressed))
        .toString("utf8")
        .split("\n")
        .filter((line) => line.length > 0);
      const records: DatasetRecord[] = [];
      let malformed = 0;
      for (const [i, line] of lines.entries()) {
        let record: DatasetRecord;
        try {
          record = JSON.parse(line) as DatasetRecord;
        } catch {
          // One bad line loses that record, not the part (or every part after it).
          malformed += 1;
          continue;
        }
        if (record.id) {
          records.push(record);
          continue;
        }
        const digest = createHash("sha256")
          .update(`${old.key}:${i}`)
          .digest("hex");
        records.push({ ...record, id: `rec_${digest.slice(0, 16)}` });
      }
      if (malformed > 0) {
        log("warn", "legacy dataset part had malformed lines; skipped them", {
          dataset_id: old.dataset_id,
          key: old.key,
          malformed,
        });
      }
      const part = await writeRecordsPart(
        storage,
        (sha) => datasetPartKey(old.workspace_id, old.dataset_id, sha),
        records,
      );
      await store.datasets.convertPart(old.key, part);
      log("info", "converted a legacy dataset part to Parquet", {
        dataset_id: old.dataset_id,
        rows: part.rows,
      });
    } catch (error) {
      // A part that can't convert (corrupt gzip) waits for a later tick, behind the parts
      // that can; after MAX_FAILURES it converts as empty.
      await store.datasets.legacyPartFailed(old.key);
      log("error", "legacy dataset part failed to convert", {
        dataset_id: old.dataset_id,
        key: old.key,
        error: error instanceof Error ? error.message : String(error),
      });
      continue;
    }
    if ((await store.unreferencedKeys([old.key])).includes(old.key)) {
      await storage.delete(old.key).catch(() => undefined);
    }
  }

  return legacy.length;
};
