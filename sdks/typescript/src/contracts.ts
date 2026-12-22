import { GradError } from "./transport.js";

/** The shape of a deployed model. */
export type ModelKind = "decision" | "router" | "embedding" | "chat" | (string & {});

/** A trained decision question: type, options in trained order, and the trained wording (`defined` false when it couldn't be read). */
export interface ContractQuestion {
  name: string;
  type: "choice" | "noul" | "score";
  options: string[];
  instructions: unknown;
  criteria: unknown;
  defined: boolean;
  /** score trained from a schema: each level's native value, in level order; labels and answers map by value. */
  levels?: (string | number)[] | undefined;
}

/** A deployed version's contract (docs/MODEL_CONTRACTS.md). */
export interface Contract {
  kind: ModelKind;
  model: string;
  version: string;
  versionId: string;
  fingerprint: string;
  input: "state" | "messages" | "text";
  embedding?: Record<string, unknown>;
  /** decision: the trained questions, in trained order. */
  questions: ContractQuestion[];
  /** router: the candidates, in trained order. */
  candidates: string[];
  /** router: the trained fallback model. */
  fallback: string | null;
  baseModel: string | null;
  /** The grad artifact the version serves (`name@version`), when known. */
  artifact: string | null;
  /** The gateway model id of this version: `org/model/version`. */
  servedAs: string;
}

/** Your typing compared with a deployed contract: `errors` are structural, `warnings` harmless. */
export interface ContractCheck {
  contract: Contract;
  localFingerprint: string;
  errors: string[];
  warnings: string[];
  ok: boolean;
}

/** Base of the errors a deployed-model handle throws. `cause` is the underlying error. */
export class DeployedModelError extends GradError {}

/** Your schema or candidates differ structurally from what the deployed version was trained on. */
export class ContractMismatch extends DeployedModelError {
  readonly check: ContractCheck;

  constructor(check: ContractCheck) {
    const lines = check.errors.map((e) => `  - ${e}`).join("\n");
    super(`${check.contract.model}@${check.contract.version} doesn't match your ${check.contract.kind} typing:\n${lines}`, { code: "contract_mismatch" });
    this.check = check;
  }
}

export const KINDS: Record<string, ModelKind> = { decision_bundle: "decision", router_bundle: "router", encoder_safetensors: "embedding" };

/** Sorted keys (by code point), no whitespace; strings escaped as JSON.stringify does. */
export const canonicalJson = (value: unknown): string => {
  if (value === null || typeof value !== "object") return JSON.stringify(value) ?? "null";
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  const entries = Object.entries(value as Record<string, unknown>).filter(([, v]) => v !== undefined);
  entries.sort(([a], [b]) => compareCodePoints(a, b));
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonicalJson(v)}`).join(",")}}`;
};

const compareCodePoints = (a: string, b: string): number => {
  const x = [...a];
  const y = [...b];
  for (let i = 0; i < Math.min(x.length, y.length); i++) {
    const d = x[i]!.codePointAt(0)! - y[i]!.codePointAt(0)!;
    if (d !== 0) return d;
  }
  return x.length - y.length;
};

/** Lowercase hex SHA-256 of the canonical JSON of `structure`. */
export const fingerprint = async (structure: unknown): Promise<string> => {
  const bytes = new TextEncoder().encode(canonicalJson(structure));
  const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
};

/** What a shape's fingerprint covers: its structure, never its wording. */
export const structure = (kind: ModelKind, parts: { questions?: { name: string; type: string; options: readonly string[] }[]; candidates?: readonly string[]; fallback?: string | null; baseModel?: string | null; embedding?: Record<string, unknown> | undefined }): unknown => {
  if (kind === "decision") return Object.fromEntries((parts.questions ?? []).map((q) => [q.name, { type: q.type, options: [...q.options] }]));
  if (kind === "router") return { candidates: [...(parts.candidates ?? [])].sort(compareCodePoints), fallback: parts.fallback ?? null };
  if (kind === "embedding") return parts.embedding;
  return { base_model: parts.baseModel ?? null };
};

const record = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};

const question = (name: string, raw: unknown, definition: unknown): ContractQuestion => {
  const q = record(raw);
  const type = q.type;
  const options = q.options;
  if ((type !== "choice" && type !== "noul" && type !== "score") || !Array.isArray(options) || options.length === 0) {
    throw new GradError(`The deployed question '${name}' is malformed.`, { code: "invalid_contract" });
  }
  const wording = "criteria" in q ? q : record(definition);
  const defined = "criteria" in wording;
  const levels = q.levels ?? record(definition).levels ?? undefined;
  if (levels !== undefined && (type !== "score" || !Array.isArray(levels) || levels.length !== options.length)) {
    // A malformed scale can't be checked; dropping it would pass a mismatch silently.
    throw new GradError(`The deployed question '${name}' has malformed levels (one per option, score questions only).`, { code: "invalid_contract" });
  }
  return {
    name,
    type,
    options: options.map(String),
    instructions: defined ? (wording.instructions ?? null) : null,
    criteria: defined ? (wording.criteria ?? null) : null,
    defined,
    ...(levels !== undefined ? { levels: levels as (string | number)[] } : {}),
  };
};

/** A version's contract: its `contract` field when the server sends one, else derived from its adapter (and the artifact manifest's question wording). */
export const contractFromVersion = async (model: string, org: string, version: Record<string, unknown>, definitions: Record<string, unknown> = {}): Promise<Contract> => {
  const name = String(version.name ?? version.id ?? "");
  const adapter = record(version.adapter);
  const source = record(adapter.source);
  const artifact = typeof source.artifact_id === "string" && source.artifact_id !== "" ? source.artifact_id : null;
  const sent = record(version.contract);
  const fromServer = typeof sent.kind === "string";
  const kind: ModelKind = fromServer ? (sent.kind as string) : (KINDS[String(adapter.format ?? "")] ?? "chat");
  let questions: ContractQuestion[] = [];
  let candidates: string[] = [];
  let fallback: string | null = null;
  let baseModel: string | null = null;
  let embedding: Record<string, unknown> | undefined;
  if (kind === "decision") {
    const raw = fromServer ? record(record(sent.decision).questions) : record(adapter.questions);
    if (Object.keys(raw).length === 0) throw new GradError(`${model}'s version ${name} lists no trained questions.`, { code: "invalid_contract" });
    questions = Object.entries(raw).map(([q, v]) => question(q, v, definitions[q]));
  } else if (kind === "router") {
    const block = fromServer ? record(sent.router) : { candidates: adapter.candidates, fallback: adapter.fallback_model };
    if (!Array.isArray(block.candidates) || block.candidates.length === 0) throw new GradError(`${model}'s version ${name} lists no router candidates.`, { code: "invalid_contract" });
    candidates = block.candidates.map(String);
    fallback = typeof block.fallback === "string" && block.fallback !== "" ? block.fallback : null;
  } else {
    const block = fromServer ? record(sent[kind]) : adapter;
    const base = fromServer ? block.base_model : version.base_model_id;
    baseModel = typeof base === "string" && base !== "" ? base : null;
    if (kind === "embedding") {
      embedding = {
        base_model: baseModel,
        dimensions: block.dimensions ?? null,
        max_seq_length: block.max_seq_length ?? null,
        normalize: block.normalize ?? null,
        pooling: block.pooling ?? null,
      };
    }
  }
  return {
    kind,
    model,
    version: fromServer && typeof sent.version === "string" ? sent.version : name,
    versionId: fromServer && typeof sent.version_id === "string" ? sent.version_id : String(version.id ?? ""),
    fingerprint: await fingerprint(structure(kind, { questions, candidates, fallback, baseModel, embedding })),
    input: kind === "decision" ? "state" : kind === "embedding" ? "text" : "messages",
    ...(embedding ? { embedding } : {}),
    questions,
    candidates,
    fallback,
    baseModel,
    artifact,
    servedAs: `${org}/${model}/${name}`,
  };
};

/** The contract as JSON (docs/MODEL_CONTRACTS.md). */
export const contractJson = (c: Contract): Record<string, unknown> => {
  const out: Record<string, unknown> = { kind: c.kind, model: c.model, version: c.version, version_id: c.versionId, fingerprint: c.fingerprint, input: c.input };
  if (c.kind === "decision") {
    out.decision = {
      questions: Object.fromEntries(
        c.questions.map((q) => [q.name, { type: q.type, options: q.options, instructions: q.instructions, criteria: q.criteria, ...(q.levels ? { levels: q.levels } : {}) }]),
      ),
    };
  } else if (c.kind === "router") out.router = { candidates: c.candidates, fallback: c.fallback };
  else if (c.kind === "embedding") out.embedding = { ...c.embedding };
  else out.chat = { base_model: c.baseModel };
  return out;
};

/** Your router candidates compared with the deployed router's: a candidate it can't choose is an error; trained ones you leave out a warning. */
export const checkRouter = async (local: readonly string[] | undefined, contract: Contract, fallback?: string): Promise<ContractCheck> => {
  const trained = contract.candidates;
  const mine = local ?? trained;
  const errors = mine.filter((c) => !trained.includes(c)).map((c) => `'${c}' is not a candidate the deployed router was trained on (trained: ${trained.join(", ")})`);
  const warnings = trained.filter((c) => !mine.includes(c)).map((c) => `'${c}' is a trained candidate your candidates leave out (never offered)`);
  if (fallback !== undefined && contract.fallback && fallback !== contract.fallback) {
    warnings.push(`the router was trained with fallback '${contract.fallback}'; this handle falls back to '${fallback}'`);
  }
  const localFingerprint = await fingerprint(structure("router", { candidates: mine, fallback: fallback ?? contract.fallback }));
  return { contract, localFingerprint, errors, warnings, ok: errors.length === 0 };
};

/** A one-line-per-difference report, as `grad check` prints it. */
export const checkReport = (check: ContractCheck): string =>
  [
    `${check.ok ? "✓" : "✗"} ${check.contract.model}@${check.contract.version} (${check.contract.kind}, fingerprint ${check.contract.fingerprint.slice(0, 12)})`,
    ...check.errors.map((e) => `  error: ${e}`),
    ...check.warnings.map((w) => `  warning: ${w}`),
  ].join("\n");
