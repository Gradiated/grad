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
export const convertLegacyParts = async (
  deps: Pick<AppDependencies, "store" | "storage">,
  limit = PARTS_PER_TICK,
): Promise<number> => {
  const { store, storage } = deps;
  const legacy = await store.datasets.listLegacyParts(limit);
  for (const old of legacy) {
    let compressed: Uint8Array;
    try {
      compressed = await storage.get(old.key);
    } catch (error) {
      if (!(error instanceof ObjectNotFoundError)) throw error;
      // Its records were already unreadable (410): the part becomes an
      // empty segment so the dataset's other parts fold and read again.
      log("warn", "legacy dataset part missing; converted as empty", {
        dataset_id: old.dataset_id,
        key: old.key,
      });
      await store.datasets.convertPart(
        old.key,
        await writeRecordsPart(
          storage,
          (sha) => datasetPartKey(old.workspace_id, old.dataset_id, sha),
          [],
        ),
      );
      continue;
    }
    const lines = (await gunzip(compressed))
      .toString("utf8")
      .split("\n")
      .filter((line) => line.length > 0);
    const records = lines.map((line, i) => {
      const record = JSON.parse(line) as DatasetRecord;
      if (record.id) return record;
      const digest = createHash("sha256")
        .update(`${old.key}:${i}`)
        .digest("hex");
      return { ...record, id: `rec_${digest.slice(0, 16)}` };
    });
    const part = await writeRecordsPart(
      storage,
      (sha) => datasetPartKey(old.workspace_id, old.dataset_id, sha),
      records,
    );
    await store.datasets.convertPart(old.key, part);
    if ((await store.unreferencedKeys([old.key])).includes(old.key)) {
      await storage.delete(old.key).catch(() => undefined);
    }
    log("info", "converted a legacy dataset part to Parquet", {
      dataset_id: old.dataset_id,
      rows: part.rows,
    });
  }

  return legacy.length;
};
