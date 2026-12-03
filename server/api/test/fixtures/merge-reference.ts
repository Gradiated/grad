import type { SegmentRow } from "../../src/segments/format.js";
import {
  applyRow,
  emptyFacts,
  mergedRow,
  passesScoreFilter,
  type Facts,
} from "../../src/segments/merge.js";

/**
 * The reference merge of rows in ingestion order (tests only: production
 * merging is the worker's fold job): one row per id with content, in the
 * order of each id's latest content, score filters applied, pending ids
 * dropped. With `keepAll`, the fold's full state instead: pending ids as
 * `update` rows and records failing their score filter kept, in first-seen
 * order.
 */
export const mergeRows = (
  rows: Iterable<SegmentRow>,
  options: { keepAll?: boolean } = {},
): SegmentRow[] => {
  const state = new Map<
    string,
    {
      content: SegmentRow | null;
      at: number;
      last: number;
      facts: Facts;
      hash: bigint;
    }
  >();
  let at = 0;
  for (const row of rows) {
    at += 1;
    const entry = state.get(row.id) ?? {
      content: null,
      at: 0,
      last: 0,
      facts: emptyFacts(),
      hash: row.id_hash,
    };
    entry.last = at;
    applyRow(entry.facts, row);
    if (row.kind === "record") {
      entry.content = row;
      entry.at = at;
    }
    state.set(row.id, entry);
  }

  if (options.keepAll) {
    // A fold's delta order: each id at its latest content (else latest update).
    return [...state.entries()]
      .sort(
        ([, a], [, b]) =>
          (a.content ? a.at : a.last) - (b.content ? b.at : b.last),
      )
      .map(([id, e]) =>
        e.content
          ? mergedRow(e.content, e.facts)
          : {
              id,
              id_hash: e.hash,
              seq: 0n,
              kind: "update" as const,
              ts: null,
              session_id: null,
              source: null,
              tags: null,
              scores: e.facts.scores,
              metadata: null,
              score_filter: null,
              expected_output: e.facts.expected,
              payload: null,
            },
      );
  }

  return [...state.values()]
    .filter((e) => e.content !== null)
    .sort((a, b) => a.at - b.at)
    .map((e) => mergedRow(e.content as SegmentRow, e.facts))
    .filter(passesScoreFilter);
};

/**
 * What readers show for a base plus a delta before the next major fold
 * (docs/DATASET_STORAGE.md, "Provisional reads"): a delta record is read as the
 * delta has it, so an id with a record in the delta drops its base rows; every
 * other id merges exactly.
 */
export const provisionalRows = (
  base: SegmentRow[],
  delta: SegmentRow[],
): SegmentRow[] => {
  const resent = new Set(
    delta.filter((r) => r.kind === "record").map((r) => r.id),
  );

  return mergeRows([...base.filter((r) => !resent.has(r.id)), ...delta]);
};
