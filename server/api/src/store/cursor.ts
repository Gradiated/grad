import { invalid } from "../errors.js";
import type { Page } from "./types.js";

type CursorValue = string | number;

/** Opaque keyset cursor: base64url JSON array of the sort key of the last row. */
export const encodeCursor = (values: readonly CursorValue[]): string =>
  Buffer.from(JSON.stringify(values), "utf8").toString("base64url");

const malformed = () =>
  invalid("invalid_cursor", "The pagination cursor is malformed.");

/** A cursor field: PG int4 (`int`), PG bigint (`bigint`), UTF-8 text, or ISO-8601 timestamp. */
type CursorField = "int" | "bigint" | "text" | "time";

type Decoded<F extends readonly CursorField[]> = {
  [K in keyof F]: F[K] extends "int" | "bigint" ? number : string;
};

const PG_INT32_MIN = -2_147_483_648;
const PG_INT32_MAX = 2_147_483_647;
const MAX_CURSOR_LENGTH = 4096;
const ISO_TIME_RE =
  /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,9})?(Z|[+-]\d{2}:\d{2})$/;

const fits = (field: CursorField, value: unknown): boolean => {
  if (field === "int") {
    return (
      typeof value === "number" &&
      Number.isInteger(value) &&
      value >= PG_INT32_MIN &&
      value <= PG_INT32_MAX
    );
  }
  if (field === "bigint") {
    return typeof value === "number" && Number.isSafeInteger(value);
  }
  if (typeof value !== "string" || value.includes("\0")) return false;
  if (field === "text") return true;

  return ISO_TIME_RE.test(value) && !Number.isNaN(Date.parse(value));
};

/**
 * The sort key a cursor holds, one value per `fields` entry. A cursor that
 * isn't one (tampered, or from another list) is a 422 invalid_cursor, never
 * a value the query would choke on.
 */
export const decodeCursor = <const F extends readonly CursorField[]>(
  cursor: string | undefined,
  fields: F,
): Decoded<F> | null => {
  if (cursor === undefined) return null;
  if (cursor.length > MAX_CURSOR_LENGTH) throw malformed();

  let parsed: unknown;
  try {
    parsed = JSON.parse(Buffer.from(cursor, "base64url").toString("utf8"));
  } catch {
    throw malformed();
  }

  if (
    !Array.isArray(parsed) ||
    parsed.length !== fields.length ||
    !fields.every((field, i) => fits(field, parsed[i]))
  ) {
    throw malformed();
  }

  return parsed as Decoded<F>;
};

/** A cursor holding one non-negative integer (an offset or an event seq); 0 without one. */
export const decodeIntCursor = (cursor: string | undefined): number => {
  const value = decodeCursor(cursor, ["bigint"])?.[0] ?? 0;
  if (value < 0) throw malformed();

  return value;
};

/**
 * Trims a `limit + 1` result set to a page, deriving the next cursor from the
 * last returned row.
 */
export const toPage = <T>(
  rows: readonly T[],
  limit: number,
  keyOf: (row: T) => readonly CursorValue[],
): Page<T> => {
  const data = rows.slice(0, limit);
  const last = data[data.length - 1];

  return {
    data,
    next_cursor: rows.length > limit && last ? encodeCursor(keyOf(last)) : null,
  };
};
