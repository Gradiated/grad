import type { DatasetRecord } from "../contracts.js";
import { rowToRecord, type SegmentRow } from "./format.js";

/**
 * The merge of a dataset version's rows into one record per id
 * (docs/DATASET_STORAGE.md, "Records and the merge rule"): per-field last
 * write wins, in ingestion order.
 *
 * - content (payload, timestamp, metadata, score filter, ...): the latest
 *   `record` row;
 * - scores: per name, the latest write of any row;
 * - expected_output: the latest non-null write of any row (else the
 *   content's own, which may be an explicit null);
 * - an id with only `update` rows is pending: kept, never shown;
 * - a record with a score filter shows only once its merged scores pass.
 *
 * Every field is a "latest" over an ordered input, so merging a merged run of
 * rows with later rows equals merging all of them: compaction composes.
 * `grad_trainer/dataset_sql.py` is the same rule in SQL.
 */
export interface Facts {
  scores: Record<string, number> | null;
  /** The latest non-null expected_output (JSON text), or null. */
  expected: string | null;
}

export const emptyFacts = (): Facts => ({ scores: null, expected: null });

const isNullJson = (text: string | null): boolean =>
  text === null || text === "null";

/** `facts` with `row`'s writes applied after them (in place). */
export const applyRow = (
  facts: Facts,
  row: Pick<SegmentRow, "scores" | "expected_output">,
): Facts => {
  if (row.scores !== null) {
    facts.scores = { ...(facts.scores ?? {}), ...row.scores };
  }
  if (!isNullJson(row.expected_output)) facts.expected = row.expected_output;

  return facts;
};

/** `later` applied after `earlier` (a new object). */
export const combineFacts = (earlier: Facts, later: Facts): Facts => ({
  scores:
    earlier.scores === null && later.scores === null
      ? null
      : { ...(earlier.scores ?? {}), ...(later.scores ?? {}) },
  expected: later.expected ?? earlier.expected,
});

/** The merged row: `content` with `facts` applied. */
export const mergedRow = (content: SegmentRow, facts: Facts): SegmentRow => ({
  ...content,
  scores: facts.scores,
  expected_output: facts.expected ?? content.expected_output,
});

/** `grad_trainer/segments.py::passes_score_filter`. */
export const passesScoreFilter = (row: SegmentRow): boolean => {
  if (row.score_filter === null) return true;
  const rule = JSON.parse(row.score_filter) as unknown;
  if (!rule || typeof rule !== "object" || Array.isArray(rule)) return true;
  const { has_feedback: hasFeedback, min_score: min } = rule as {
    has_feedback?: unknown;
    min_score?: unknown;
  };
  const named = row.scores ?? {};
  const scores = Object.values(named);
  if (
    hasFeedback === true &&
    scores.length === 0 &&
    isNullJson(row.expected_output)
  ) {
    return false;
  }
  if (typeof min === "number") {
    return scores.length > 0 && scores.every((v) => v >= min);
  }
  if (min && typeof min === "object" && !Array.isArray(min)) {
    return Object.entries(min as Record<string, unknown>).every(
      ([name, floor]) =>
        typeof floor === "number" &&
        typeof named[name] === "number" &&
        named[name] >= floor,
    );
  }

  return true;
};

/** A merged, visible row as its wire record. */
export const visibleRecord = (row: SegmentRow): DatasetRecord =>
  rowToRecord(row, { admitted: true });

/**
 * Merges rows given in ingestion order (tests and small in-memory inputs):
 * one row per id with content, in the order of each id's latest content,
 * score filters applied. Pending ids are dropped.
 */
export const mergeRows = (rows: Iterable<SegmentRow>): SegmentRow[] => {
  const state = new Map<
    string,
    { content: SegmentRow | null; at: number; facts: Facts }
  >();
  let at = 0;
  for (const row of rows) {
    at += 1;
    const entry = state.get(row.id) ?? {
      content: null,
      at: 0,
      facts: emptyFacts(),
    };
    applyRow(entry.facts, row);
    if (row.kind === "record") {
      entry.content = row;
      entry.at = at;
    }
    state.set(row.id, entry);
  }

  return [...state.values()]
    .filter((e) => e.content !== null)
    .sort((a, b) => a.at - b.at)
    .map((e) => mergedRow(e.content as SegmentRow, e.facts))
    .filter(passesScoreFilter);
};
