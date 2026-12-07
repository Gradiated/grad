import { fingerprint, structure } from "./contracts.js";
import { GradError } from "./transport.js";

/**
 * Your decision schema as decision questions. Each field is one question; its description is the
 * question text. Through JSON Schema: `boolean` is yes/no (SystemOne `noul`), an enum of strings is a
 * `choice`, a bounded integer or an enum of integers is a `score`, `grad.ordinal(...)` makes string
 * levels a score and `grad.options(...)` describes options. Anything else is an error naming the
 * field. Every SDK implements these rules and checks tests/fixtures/contracts/schemas.json.
 */

export const MAX_QUESTIONS = 64;
/** Field names a decision result keeps for its metadata (r.id, r.version, ...), in every SDK. */
export const RESERVED_NAMES = ["answers", "data", "fallback", "fallbackReason", "id", "model", "requestId", "serverLatencyMs", "usage", "value", "values", "version"];
const MAX_OPTIONS = 255;
const ORDINAL_KEY = "x-grad-ordinal";
const OPTIONS_KEY = "x-grad-options";

/** A schema field can't be a decision question (`field` names it). */
export class DecisionSchemaError extends GradError {
  readonly field: string | null;

  constructor(message: string, field: string | null = null) {
    super(message, { code: "invalid_schema" });
    this.field = field;
  }
}

/** One question from your schema: SystemOne type, option keys, wording and each option's native value. */
export interface LocalQuestion {
  name: string;
  kind: "yes_no" | "choice" | "score";
  type: "noul" | "choice" | "score";
  options: string[];
  instructions: string;
  criteria: unknown;
  values: (string | number | boolean)[];
}

/** Anything with a Standard Schema output type (Zod, Valibot, ArkType). */
export interface StandardLike<O = unknown> {
  readonly "~standard": { readonly version: 1; readonly vendor: string; readonly types?: { readonly input: unknown; readonly output: O } | undefined };
}

/** The type a schema validates to: `grad.Infer<typeof Triage>`. */
export type Infer<S> = S extends StandardLike<infer O> ? O : S extends { _output: infer O } ? O : Record<string, unknown>;

type JsonSchema = Record<string, unknown>;

const record = (value: unknown): JsonSchema =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? (value as JsonSchema) : {};

type Metaable = { meta?: (m: Record<string, unknown>) => unknown };

const annotate = <S>(schema: S, extra: Record<string, unknown>): S => {
  const meta = (schema as Metaable).meta;
  if (typeof meta === "function") {
    const existing = record((schema as unknown as { meta: () => unknown }).meta.call(schema));
    return meta.call(schema, { ...existing, ...mergeExtra(existing, extra) }) as S;
  }
  if (schema !== null && typeof schema === "object" && ("type" in schema || "enum" in schema)) {
    return { ...(schema as JsonSchema), ...extra } as S;
  }
  throw new TypeError("grad.ordinal/grad.options annotate a Zod schema (one with .meta()) or a JSON Schema object.");
};

const mergeExtra = (existing: JsonSchema, extra: Record<string, unknown>): Record<string, unknown> =>
  OPTIONS_KEY in extra ? { [OPTIONS_KEY]: { ...record(existing[OPTIONS_KEY]), ...record(extra[OPTIONS_KEY]) } } : extra;

/** Ordered string levels: `grad.ordinal(z.enum(["low", "mid", "high"]))` is a score question. */
export const ordinal = <S>(schema: S): S => annotate(schema, { [ORDINAL_KEY]: true });

/** Per-option descriptions: `grad.options(z.enum(["billing", "technical"]), { billing: "Charges, refunds" })`. */
export const options = <S>(schema: S, descriptions: Record<string, string | null>): S => {
  for (const [key, value] of Object.entries(descriptions)) {
    if (value !== null && typeof value !== "string") throw new TypeError(`grad.options: '${key}' must be a string description.`);
  }
  return annotate(schema, { [OPTIONS_KEY]: descriptions });
};

/** A JSON Schema from a Standard JSON Schema object, a schema with `toJSONSchema()`/`toJsonSchema()`, a Zod 4 schema (with `zod` installed) or a JSON Schema object. */
export const jsonSchemaOf = async (schema: unknown): Promise<JsonSchema> => {
  const s = schema as Record<string, unknown> & { "~standard"?: { jsonSchema?: { output?: (o: object) => unknown } } };
  const standard = s?.["~standard"]?.jsonSchema?.output;
  if (typeof standard === "function") return record(standard.call(s["~standard"]!.jsonSchema, { target: "draft-2020-12" }));
  for (const method of ["toJSONSchema", "toJsonSchema"]) {
    const fn = s?.[method];
    if (typeof fn === "function") return record((fn as () => unknown).call(s));
  }
  if (s !== null && typeof s === "object" && "_zod" in s) {
    const name = "zod";
    const z = (await import(name).catch(() => undefined)) as { toJSONSchema?: (x: unknown) => unknown } | undefined;
    if (typeof z?.toJSONSchema === "function") return record(z.toJSONSchema(s));
    throw new TypeError("This Zod schema needs zod 4 (z.toJSONSchema) installed beside @gradiated/grad.");
  }
  if (s !== null && typeof s === "object" && ("properties" in s || "type" in s)) return s as JsonSchema;
  throw new TypeError("schema must be a Zod or Standard Schema object (Valibot, ArkType) or a JSON Schema object.");
};

/** Your schema's fields as decision questions, in field order. */
export const decisionQuestions = (root: JsonSchema, { requireDescriptions = true } = {}): LocalQuestion[] => {
  const title = typeof root.title === "string" ? root.title : "schema";
  const resolved = resolve(root, root);
  const properties = record(resolved.properties);
  if ((resolved.type !== undefined && resolved.type !== "object") || Object.keys(properties).length === 0) {
    throw new DecisionSchemaError(`${title}: a decision schema is an object with at least one field.`);
  }
  const names = Object.keys(properties);
  if (names.length > MAX_QUESTIONS) throw new DecisionSchemaError(`${title} has ${names.length} fields; a decision model answers at most ${MAX_QUESTIONS} questions.`);
  return names.map((name) => toQuestion(name, properties[name], root, requireDescriptions));
};

export const localFingerprint = (questions: LocalQuestion[]): Promise<string> => fingerprint(structure("decision", { questions }));

/** The question as DecisionModelRecipe({ schema }) trains it: SystemOne's shape plus, for a score, `levels` (each level's native value, so labels map by value). */
export const recipeQuestionJson = (q: LocalQuestion): Record<string, unknown> => ({
  ...questionJson(q),
  ...(q.type === "score" ? { levels: q.values } : {}),
});

/** The question as SystemOne takes it. */
export const questionJson = (q: LocalQuestion): Record<string, unknown> => ({
  type: q.type,
  instructions: q.instructions,
  ...(q.criteria === null ? {} : { criteria: q.criteria }),
});

const levels = (n: number): string[] => Array.from({ length: n }, (_, i) => String(i));

const toQuestion = (name: string, prop: unknown, root: JsonSchema, requireDescriptions: boolean): LocalQuestion => {
  if (name.length < 1 || name.length > 200 || name.includes(".")) throw new DecisionSchemaError(`Field '${name}': question names are 1 to 200 characters without '.'.`, name);
  if (RESERVED_NAMES.includes(name)) throw new DecisionSchemaError(`Field '${name}' is reserved for a decision's metadata (${RESERVED_NAMES.join(", ")}); rename the field.`, name);
  const schema = resolve(prop, root);
  const description = typeof schema.description === "string" ? schema.description : "";
  if (requireDescriptions && !description.trim()) {
    throw new DecisionSchemaError(`Field '${name}' needs a description: it is the question the model answers (.describe(...)).`, name);
  }
  const described = record(schema[OPTIONS_KEY]) as Record<string, string | null>;
  const type = schema.type;
  let values = Array.isArray(schema.enum) ? (schema.enum as unknown[]) : "const" in schema ? [schema.const] : undefined;

  if (type === "boolean" && values === undefined) {
    known(name, described, ["true", "false"]);
    const criteria = Object.fromEntries(["true", "false"].filter((k) => k in described).map((k) => [k, described[k]]));
    return { name, kind: "yes_no", type: "noul", options: ["true", "false"], instructions: description, criteria: Object.keys(criteria).length ? criteria : null, values: [true, false] };
  }
  if (values !== undefined && values.length > 0 && values.every((v) => typeof v === "string")) {
    const strings = values as string[];
    if (new Set(strings).size !== strings.length || strings.length < 2 || strings.length > MAX_OPTIONS) {
      throw new DecisionSchemaError(`Field '${name}': a choice needs 2 to ${MAX_OPTIONS} distinct options.`, name);
    }
    known(name, described, strings);
    if (schema[ORDINAL_KEY] === true) {
      return { name, kind: "score", type: "score", options: levels(strings.length), instructions: description, criteria: strings.map((v) => described[v] || v), values: strings };
    }
    return { name, kind: "choice", type: "choice", options: strings, instructions: description, criteria: Object.fromEntries(strings.map((v) => [v, described[v] ?? null])), values: strings };
  }
  if (values !== undefined && values.length > 0 && values.every((v) => Number.isInteger(v))) {
    values = [...new Set(values as number[])].sort((a, b) => a - b);
    return score(name, description, values as number[], described);
  }
  if (type === "integer") {
    const low = bound(schema, "minimum", "exclusiveMinimum", 1);
    const high = bound(schema, "maximum", "exclusiveMaximum", -1);
    if (low === undefined || high === undefined) {
      throw new DecisionSchemaError(`Field '${name}': an integer is a score question only with bounds (.min(1).max(5)) or as an enum of integers.`, name);
    }
    // Checked before building the levels: an unbounded int (Zod emits ±MAX_SAFE_INTEGER) has billions.
    const count = high - low + 1;
    if (count < 2 || count > MAX_OPTIONS) throw new DecisionSchemaError(`Field '${name}': a score needs 2 to ${MAX_OPTIONS} levels, got ${count}.`, name);
    return score(name, description, Array.from({ length: count }, (_, i) => low + i), described);
  }
  const shown = typeof type === "string" ? type : "properties" in schema ? "object" : "this type";
  throw new DecisionSchemaError(`Field '${name}' (${shown}) can't be a decision question: use a boolean (yes/no), an enum (choice), or a bounded integer (score).`, name);
};

const score = (name: string, description: string, values: number[], described: Record<string, string | null>): LocalQuestion => {
  if (values.length < 2 || values.length > MAX_OPTIONS) throw new DecisionSchemaError(`Field '${name}': a score needs 2 to ${MAX_OPTIONS} levels, got ${values.length}.`, name);
  known(name, described, values.map(String));
  return { name, kind: "score", type: "score", options: levels(values.length), instructions: description, criteria: values.map((v) => described[String(v)] || String(v)), values };
};

const bound = (schema: JsonSchema, inclusive: string, exclusive: string, step: number): number | undefined => {
  const a = schema[inclusive];
  if (typeof a === "number" && Number.isInteger(a)) return a;
  const b = schema[exclusive];
  if (typeof b === "number" && Number.isInteger(b)) return b + step;
  return undefined;
};

const known = (name: string, described: Record<string, unknown>, keys: string[]): void => {
  const unknown = Object.keys(described).filter((k) => !keys.includes(k));
  if (unknown.length > 0) throw new DecisionSchemaError(`Field '${name}': grad.options names ${JSON.stringify(unknown)}, which aren't its options ${JSON.stringify(keys)}.`, name);
};

/** `schema` with `$ref`s, single `allOf` wrappers and nullable `anyOf`/`oneOf` unwrapped; outer keys win. */
const resolve = (schema: unknown, root: JsonSchema, depth = 0): JsonSchema => {
  if (schema === null || typeof schema !== "object" || Array.isArray(schema) || depth > 16) return {};
  const s = schema as JsonSchema;
  const outer: JsonSchema = Object.fromEntries(Object.entries(s).filter(([k]) => !["$ref", "allOf", "anyOf", "oneOf"].includes(k)));
  let inner: JsonSchema = {};
  if (typeof s.$ref === "string") inner = resolve(pointer(root, s.$ref), root, depth + 1);
  for (const key of ["allOf", "anyOf", "oneOf"]) {
    const parts = s[key];
    if (Array.isArray(parts)) {
      const real = parts.filter((p) => record(p).type !== "null");
      if (real.length === 1) inner = resolve(real[0], root, depth + 1);
      else if (real.length > 1) return { ...outer, type: "union" };
    }
  }
  if (Array.isArray(outer.type)) {
    const types = (outer.type as unknown[]).filter((t) => t !== "null");
    outer.type = types.length === 1 ? types[0] : "union";
  }
  return { ...inner, ...outer };
};

const pointer = (root: JsonSchema, ref: string): unknown => {
  if (!ref.startsWith("#/")) return {};
  let node: unknown = root;
  for (const raw of ref.slice(2).split("/")) {
    const part = raw.replaceAll("~1", "/").replaceAll("~0", "~");
    const r = record(node);
    if (!(part in r)) return {};
    node = r[part];
  }
  return node;
};
