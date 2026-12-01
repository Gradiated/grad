import { createHash } from "node:crypto";
import path from "node:path";
import { Readable, Transform } from "node:stream";
import { pipeline } from "node:stream/promises";
import { createGunzip, createGzip } from "node:zlib";

import { parse as parseToml } from "smol-toml";
import * as tar from "tar-stream";
import { parse as parseYaml } from "yaml";

import type {
  EnvironmentFormat,
  EnvironmentTaskMeta,
} from "../contracts/environments.js";
import { ApiError, invalid } from "../errors.js";

export const MAX_ENV_BUNDLE_BYTES = 64 * 1024 * 1024;
export const MAX_ENV_UNCOMPRESSED_BYTES = 256 * 1024 * 1024;
const MAX_ENV_ENTRIES = 10_000;
const INSTRUCTION_SUMMARY_MAX = 240;

const COMPOSE_FILENAMES = [
  "docker-compose.yaml",
  "docker-compose.yml",
  "compose.yaml",
  "compose.yml",
] as const;

const PREFERRED_PRIMARY_SERVICES = ["main", "client", "app"] as const;

export type ArchiveInput = Uint8Array | ReadableStream<Uint8Array> | Readable;

export interface ParsedTarEntry {
  path: string;
  content: Uint8Array;
  mode: number;
}

export interface ParsedTarResult {
  files: Map<string, ParsedTarEntry>;
  sha256: string;
  compressedBytes: number;
}

export interface InspectedBundle {
  format: EnvironmentFormat;
  taskCount: number;
  tasksMeta: EnvironmentTaskMeta[];
  requiresCompose: boolean;
  bundleSha256: string;
  bundleBytes: number;
}

export interface RuntimeEnvironmentTask {
  name: string;
  instruction: string;
  agentTimeoutS: number;
  verifierTimeoutS: number;
  cpus: number;
  memoryMb: number;
  diskMb: number;
  shmSizeMb: number | null;
  gpu: number;
  network: "none" | "egress_allowlist" | "full";
  egressAllowlist: string[];
  env: Record<string, string>;
  workdir: string;
  image: string | null;
  dockerfilePath: string | null;
  composeYaml: string | null;
  primaryService: string | null;
  requiresCompose: boolean;
  environmentFiles: Map<string, Uint8Array>;
  testsFiles: Map<string, Uint8Array>;
  environmentFileModes?: Map<string, number> | undefined;
  testsFileModes?: Map<string, number> | undefined;
}

const bundleError = (detail: string) =>
  invalid("invalid_environment_bundle", detail);

const asRecord = (value: unknown): Record<string, unknown> =>
  value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};

const toNodeReadable = (input: ArchiveInput): Readable => {
  if (input instanceof Readable) return input;
  if (input instanceof Uint8Array) {
    return input.byteLength === 0
      ? Readable.from([])
      : Readable.from([Buffer.from(input)]);
  }

  return Readable.fromWeb(
    input as unknown as import("node:stream/web").ReadableStream<Uint8Array>,
  );
};

const validateArchivePath = (rawPath: string): string => {
  if (rawPath.includes("\0")) {
    throw bundleError("Archive entry path contains a NUL byte.");
  }
  if (rawPath.startsWith("/") || rawPath.startsWith("\\")) {
    throw bundleError(
      `Archive entry '${rawPath}' uses an absolute path, which is forbidden.`,
    );
  }
  if (/^[A-Za-z]:/.test(rawPath)) {
    throw bundleError(
      `Archive entry '${rawPath}' uses a drive-qualified path, which is forbidden.`,
    );
  }
  if (rawPath.includes("\\")) {
    throw bundleError(
      `Archive entry '${rawPath}' contains backslash separators, which are forbidden.`,
    );
  }

  const clean: string[] = [];
  for (const part of rawPath.split("/")) {
    if (part === "" || part === ".") continue;
    if (part === "..") {
      throw bundleError(
        `Archive entry '${rawPath}' contains '..' path traversal, which is forbidden.`,
      );
    }
    clean.push(part);
  }

  return clean.join("/");
};

const validateLinkTarget = (entryPath: string, linkTarget: string): void => {
  if (linkTarget.includes("\0")) {
    throw bundleError(
      `Archive link '${entryPath}' target contains a NUL byte.`,
    );
  }
  if (
    linkTarget.startsWith("/") ||
    linkTarget.startsWith("\\") ||
    /^[A-Za-z]:/.test(linkTarget)
  ) {
    throw bundleError(
      `Archive link '${entryPath}' -> '${linkTarget}' targets an absolute path outside the bundle root.`,
    );
  }

  const parentDir = path.posix.dirname(entryPath);
  const resolved = path.posix.normalize(
    parentDir === "." ? linkTarget : `${parentDir}/${linkTarget}`,
  );
  if (resolved === ".." || resolved.startsWith("../")) {
    throw bundleError(
      `Archive link '${entryPath}' -> '${linkTarget}' escapes the bundle root.`,
    );
  }
};

/**
 * Streams, gunzips, hashes, and parses a `.tar.gz` bundle asynchronously,
 * enforcing size, entry-count, zip-bomb, special-file, and path/link invariants.
 */
export const parseTarGzWithMeta = async (
  input: ArchiveInput,
): Promise<ParsedTarResult> => {
  if (input instanceof Uint8Array) {
    if (input.byteLength === 0) throw bundleError("Bundle archive is empty.");
    if (input.byteLength > MAX_ENV_BUNDLE_BYTES) {
      throw bundleError(
        `Bundle archive (${input.byteLength} bytes) exceeds the ${MAX_ENV_BUNDLE_BYTES} byte limit.`,
      );
    }
  }

  const hash = createHash("sha256");
  const files = new Map<string, ParsedTarEntry>();
  let compressedBytes = 0;
  let uncompressedBytes = 0;
  let totalFileBytes = 0;
  let entryCount = 0;

  const compressedMeter = new Transform({
    transform(chunk: Buffer, _enc, cb) {
      compressedBytes += chunk.byteLength;
      if (compressedBytes > MAX_ENV_BUNDLE_BYTES) {
        cb(
          bundleError(
            `Bundle archive (${compressedBytes} bytes) exceeds the ${MAX_ENV_BUNDLE_BYTES} byte limit.`,
          ),
        );
        return;
      }
      hash.update(chunk);
      cb(null, chunk);
    },
  });

  const uncompressedMeter = new Transform({
    transform(chunk: Buffer, _enc, cb) {
      uncompressedBytes += chunk.byteLength;
      if (uncompressedBytes > MAX_ENV_UNCOMPRESSED_BYTES) {
        cb(
          bundleError(
            `Decompressed bundle exceeds the ${MAX_ENV_UNCOMPRESSED_BYTES} byte safety limit.`,
          ),
        );
        return;
      }
      cb(null, chunk);
    },
  });

  const extract = tar.extract();
  extract.on("entry", (header, stream, next) => {
    const fail = (err: Error) => {
      stream.resume();
      next(err);
    };

    entryCount += 1;
    if (entryCount > MAX_ENV_ENTRIES) {
      fail(
        bundleError(
          `Archive exceeds maximum entry count (${MAX_ENV_ENTRIES}).`,
        ),
      );
      return;
    }

    let cleanPath: string;
    try {
      cleanPath = validateArchivePath(header.name);
    } catch (error) {
      fail(error as Error);
      return;
    }

    if (
      header.type === "block-device" ||
      header.type === "character-device" ||
      header.type === "fifo"
    ) {
      fail(
        bundleError(
          `Archive entry '${header.name}' has forbidden special file type '${header.type}'.`,
        ),
      );
      return;
    }

    if (header.type === "symlink" || header.type === "link") {
      try {
        validateLinkTarget(cleanPath || ".", header.linkname ?? "");
      } catch (error) {
        fail(error as Error);
        return;
      }
      stream.on("end", () => next());
      stream.resume();
      return;
    }

    if (header.type !== "file" || !cleanPath) {
      stream.on("end", () => next());
      stream.resume();
      return;
    }

    const chunks: Buffer[] = [];
    let failed = false;
    stream.on("data", (rawChunk: unknown) => {
      if (failed) return;
      const chunk = Buffer.isBuffer(rawChunk)
        ? rawChunk
        : Buffer.from(rawChunk as Uint8Array);
      totalFileBytes += chunk.byteLength;
      if (totalFileBytes > MAX_ENV_UNCOMPRESSED_BYTES) {
        failed = true;
        fail(
          bundleError(
            `Archive file contents exceed ${MAX_ENV_UNCOMPRESSED_BYTES} byte limit.`,
          ),
        );
        return;
      }
      chunks.push(chunk);
    });
    stream.on("error", (err) => {
      if (!failed) {
        failed = true;
        next(err);
      }
    });
    stream.on("end", () => {
      if (failed) return;
      files.set(cleanPath, {
        path: cleanPath,
        content: Buffer.concat(chunks),
        mode: header.mode ?? 0o644,
      });
      next();
    });
  });

  try {
    await pipeline(
      toNodeReadable(input),
      compressedMeter,
      createGunzip(),
      uncompressedMeter,
      extract,
    );
  } catch (error) {
    if (error instanceof ApiError) throw error;
    throw bundleError(
      `Invalid gzip or tar archive: ${error instanceof Error ? error.message : String(error)}`,
    );
  }

  if (compressedBytes === 0) {
    throw bundleError("Bundle archive is empty.");
  }

  return { files, sha256: hash.digest("hex"), compressedBytes };
};

export const parseTarGz = async (
  input: ArchiveInput,
): Promise<Map<string, ParsedTarEntry>> =>
  (await parseTarGzWithMeta(input)).files;

/** Deterministic async `.tar.gz` packer via `tar-stream` + `createGzip`. */
export const packTarGz = async (
  files: ReadonlyMap<string, Uint8Array>,
  modes?: ReadonlyMap<string, number> | undefined,
): Promise<Buffer> => {
  const pack = tar.pack();
  const gzip = createGzip();
  const chunks: Buffer[] = [];
  const collect = new Promise<Buffer>((resolve, reject) => {
    gzip.on("data", (chunk: Buffer) => chunks.push(chunk));
    gzip.on("error", reject);
    gzip.on("end", () => resolve(Buffer.concat(chunks)));
  });

  pack.pipe(gzip);

  const sortedPaths = [...files.keys()].sort((a, b) =>
    a < b ? -1 : a > b ? 1 : 0,
  );
  for (const relPath of sortedPaths) {
    const content = files.get(relPath);
    if (!content) continue;
    const clean = validateArchivePath(relPath);
    if (!clean) continue;

    const explicitMode = modes?.get(relPath);
    const mode =
      explicitMode !== undefined
        ? (explicitMode & 0o111) !== 0 || clean.endsWith(".sh")
          ? 0o755
          : 0o644
        : clean.endsWith(".sh")
          ? 0o755
          : 0o644;

    await new Promise<void>((resolve, reject) => {
      pack.entry(
        {
          name: clean,
          size: content.byteLength,
          mode,
          mtime: new Date(0),
        },
        Buffer.from(content),
        (err) => (err ? reject(err) : resolve()),
      );
    });
  }

  pack.finalize();

  return collect;
};

const discoverHarborTaskPrefixes = (
  files: ReadonlyMap<string, ParsedTarEntry>,
): string[] => {
  if (files.has("task.toml") && files.has("instruction.md")) return [""];

  const tomlDirs = new Set<string>();
  const instDirs = new Set<string>();
  for (const key of files.keys()) {
    const parts = key.split("/");
    const depth = parts.length - 1;
    if (depth < 1 || depth > 3) continue;
    const dir = parts.slice(0, -1).join("/");
    const base = parts.at(-1);
    if (base === "task.toml") tomlDirs.add(dir);
    if (base === "instruction.md") instDirs.add(dir);
  }

  return [...tomlDirs]
    .filter((dir) => instDirs.has(dir))
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
};

const stripSingleWrapper = (
  files: Map<string, ParsedTarEntry>,
): Map<string, ParsedTarEntry> => {
  if (files.size === 0) return files;

  const firstSegments = new Set<string>();
  for (const key of files.keys()) {
    const slash = key.indexOf("/");
    if (slash === -1) return files;
    firstSegments.add(key.slice(0, slash));
    if (firstSegments.size > 1) return files;
  }

  const [wrapper] = firstSegments;
  if (!wrapper) return files;

  const prefix = `${wrapper}/`;
  const unwrapped = new Map<string, ParsedTarEntry>();
  for (const [key, entry] of files) {
    const nextPath = key.slice(prefix.length);
    if (nextPath) unwrapped.set(nextPath, { ...entry, path: nextPath });
  }

  const isRoot =
    (unwrapped.has("task.toml") && unwrapped.has("instruction.md")) ||
    unwrapped.has("Dockerfile") ||
    unwrapped.has("environment/Dockerfile") ||
    COMPOSE_FILENAMES.some(
      (f) => unwrapped.has(f) || unwrapped.has(`environment/${f}`),
    ) ||
    discoverHarborTaskPrefixes(unwrapped).length > 0;

  return isRoot ? unwrapped : files;
};

const parseMemoryMb = (raw: unknown, fallback = 2048): number => {
  if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) {
    return Math.max(1, Math.round(raw));
  }
  if (typeof raw === "string") {
    const match = /^\s*(\d+(?:\.\d+)?)\s*([kmgKMG]i?[bB]?)?\s*$/.exec(raw);
    if (match) {
      const val = Number(match[1]);
      const unit = (match[2] ?? "m").toLowerCase();
      if (unit.startsWith("g")) return Math.max(1, Math.round(val * 1024));
      if (unit.startsWith("k")) return Math.max(1, Math.round(val / 1024));
      return Math.max(1, Math.round(val));
    }
  }

  return fallback;
};

const parsePositiveNumber = (raw: unknown, fallback: number): number => {
  if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) return raw;
  if (typeof raw === "string") {
    const n = Number(raw);
    if (Number.isFinite(n) && n > 0) return n;
  }

  return fallback;
};

const summarizeInstruction = (text: string): string => {
  const collapsed = text.replace(/\s+/g, " ").trim();

  return collapsed.length <= INSTRUCTION_SUMMARY_MAX
    ? collapsed
    : `${collapsed.slice(0, INSTRUCTION_SUMMARY_MAX - 1)}…`;
};

const detectDockerfileWorkdir = (dockerfileText: string): string | null => {
  let last: string | null = null;
  for (const match of dockerfileText.matchAll(/^\s*WORKDIR\s+([^\s#]+)/gim)) {
    const candidate = (match[1] ?? "").trim().replace(/^["']|["']$/g, "");
    if (candidate.startsWith("/")) last = candidate;
  }

  return last;
};

export const detectComposePrimaryService = (
  composeYaml: string,
): string | null => {
  let doc: unknown;
  try {
    doc = parseYaml(composeYaml);
  } catch {
    return null;
  }
  const services = Object.keys(asRecord(asRecord(doc).services));
  if (services.length === 0) return null;

  return (
    PREFERRED_PRIMARY_SERVICES.find((name) => services.includes(name)) ??
    services[0] ??
    null
  );
};

const resolveWorkdir = (
  explicit: unknown,
  fallbackSpec: unknown,
  environmentFiles: ReadonlyMap<string, Uint8Array>,
): string => {
  for (const candidate of [explicit, fallbackSpec]) {
    if (typeof candidate === "string" && candidate.trim().startsWith("/")) {
      return candidate.trim();
    }
  }
  const df = environmentFiles.get("Dockerfile");

  return (
    (df && detectDockerfileWorkdir(Buffer.from(df).toString("utf8"))) ||
    "/workspace"
  );
};

const resolveNetwork = (
  specNetwork: unknown,
  allowInternet: boolean,
): "none" | "egress_allowlist" | "full" =>
  specNetwork === "full" ||
  specNetwork === "egress_allowlist" ||
  specNetwork === "none"
    ? specNetwork
    : allowInternet
      ? "full"
      : "none";

const mergeEnvVars = (
  ...sources: Array<Record<string, unknown>>
): Record<string, string> => {
  const out: Record<string, string> = {};
  for (const src of sources) {
    for (const [k, v] of Object.entries(src)) out[k] = String(v);
  }

  return out;
};

const prefixPath = (prefix: string, rel: string): string =>
  prefix ? `${prefix}/${rel}` : rel;

const buildHarborRuntimeTask = (
  files: ReadonlyMap<string, ParsedTarEntry>,
  taskPrefix: string,
  defaultSpec: Record<string, unknown>,
  fallbackName: string,
): { meta: EnvironmentTaskMeta; runtime: RuntimeEnvironmentTask } => {
  const tomlEntry = files.get(prefixPath(taskPrefix, "task.toml"));
  const instEntry = files.get(prefixPath(taskPrefix, "instruction.md"));
  if (!tomlEntry || !instEntry) {
    throw bundleError(
      `Harbor task '${taskPrefix || fallbackName}' is missing task.toml or instruction.md.`,
    );
  }

  let parsedToml: Record<string, unknown>;
  try {
    parsedToml = asRecord(
      parseToml(Buffer.from(tomlEntry.content).toString("utf8")),
    );
  } catch (error) {
    throw bundleError(
      `Invalid task.toml in '${taskPrefix || fallbackName}': ${error instanceof Error ? error.message : String(error)}`,
    );
  }

  const metaCfg = asRecord(parsedToml.metadata);
  const agentCfg = asRecord(parsedToml.agent);
  const verifierCfg = asRecord(parsedToml.verifier);
  const envCfg = asRecord(parsedToml.environment);
  const envVarsCfg = asRecord(envCfg.env);

  const instruction = Buffer.from(instEntry.content).toString("utf8");
  const dirName = taskPrefix
    ? (taskPrefix.split("/").at(-1) ?? fallbackName)
    : fallbackName;
  const name =
    typeof metaCfg.name === "string" && metaCfg.name.trim()
      ? metaCfg.name.trim()
      : dirName;

  const agentTimeoutS = parsePositiveNumber(
    agentCfg.timeout_sec ?? agentCfg.timeout_s ?? defaultSpec.timeout_s,
    600,
  );
  const verifierTimeoutS = parsePositiveNumber(
    verifierCfg.timeout_sec ?? verifierCfg.timeout_s,
    300,
  );
  const cpus = parsePositiveNumber(
    envCfg.cpus ?? envCfg.cpu ?? defaultSpec.cpus ?? defaultSpec.cpu,
    2,
  );
  const memoryMb = parseMemoryMb(
    envCfg.memory_mb ?? envCfg.memory ?? defaultSpec.memory_mb,
    2048,
  );
  const diskMb = parseMemoryMb(
    envCfg.storage_mb ?? envCfg.disk_mb ?? defaultSpec.disk_mb,
    10240,
  );
  const rawShm =
    envCfg.shm_size_mb ?? envCfg.shm_size ?? defaultSpec.shm_size_mb;
  const shmSizeMb = rawShm !== undefined ? parseMemoryMb(rawShm, 64) : null;
  const gpu = Math.max(
    0,
    Math.floor(
      typeof envCfg.gpus === "number"
        ? envCfg.gpus
        : typeof envCfg.gpu === "number"
          ? envCfg.gpu
          : 0,
    ),
  );

  const envPrefix = prefixPath(taskPrefix, "environment/");
  const testsPrefix = prefixPath(taskPrefix, "tests/");
  const environmentFiles = new Map<string, Uint8Array>();
  const testsFiles = new Map<string, Uint8Array>();
  const environmentFileModes = new Map<string, number>();
  const testsFileModes = new Map<string, number>();

  for (const [filePath, entry] of files) {
    if (filePath.startsWith(envPrefix)) {
      const rel = filePath.slice(envPrefix.length);
      if (rel) {
        environmentFiles.set(rel, entry.content);
        environmentFileModes.set(rel, entry.mode);
      }
    } else if (filePath.startsWith(testsPrefix)) {
      const rel = filePath.slice(testsPrefix.length);
      if (rel) {
        testsFiles.set(rel, entry.content);
        testsFileModes.set(rel, entry.mode);
      }
    }
  }

  const composeBytes = COMPOSE_FILENAMES.map((f) =>
    environmentFiles.get(f),
  ).find(Boolean);
  const composeYaml = composeBytes
    ? Buffer.from(composeBytes).toString("utf8")
    : null;
  const requiresCompose = composeYaml !== null;

  const rawImage = envCfg.docker_image ?? envCfg.image ?? defaultSpec.image;
  const image =
    typeof rawImage === "string" && rawImage.trim() ? rawImage.trim() : null;
  const primaryService =
    typeof envCfg.primary_service === "string" && envCfg.primary_service.trim()
      ? envCfg.primary_service.trim()
      : composeYaml
        ? detectComposePrimaryService(composeYaml)
        : null;

  const rawAllowlist = envCfg.egress_allowlist ?? defaultSpec.egress_allowlist;

  return {
    meta: {
      name,
      instruction_summary: summarizeInstruction(instruction),
      timeout_s: agentTimeoutS,
      cpus,
      memory_mb: memoryMb,
      requires_compose: requiresCompose,
    },
    runtime: {
      name,
      instruction,
      agentTimeoutS,
      verifierTimeoutS,
      cpus,
      memoryMb,
      diskMb,
      shmSizeMb,
      gpu,
      network: resolveNetwork(
        envCfg.network ?? defaultSpec.network,
        envCfg.allow_internet === true,
      ),
      egressAllowlist: Array.isArray(rawAllowlist)
        ? rawAllowlist.map(String)
        : [],
      env: mergeEnvVars(asRecord(defaultSpec.env), envVarsCfg),
      workdir: resolveWorkdir(
        envCfg.workdir,
        defaultSpec.workdir,
        environmentFiles,
      ),
      image,
      dockerfilePath:
        !image && !requiresCompose && environmentFiles.has("Dockerfile")
          ? "Dockerfile"
          : null,
      composeYaml,
      primaryService,
      requiresCompose,
      environmentFiles,
      testsFiles,
      environmentFileModes,
      testsFileModes,
    },
  };
};

const buildSandboxRuntimeTask = (
  files: ReadonlyMap<string, ParsedTarEntry>,
  defaultSpec: Record<string, unknown>,
  fallbackName: string,
): { meta: EnvironmentTaskMeta; runtime: RuntimeEnvironmentTask } | null => {
  const hasRootCompose = COMPOSE_FILENAMES.find((f) => files.has(f));
  const hasEnvCompose = COMPOSE_FILENAMES.find((f) =>
    files.has(`environment/${f}`),
  );
  const useEnvDir = Boolean(
    hasEnvCompose || files.has("environment/Dockerfile"),
  );
  if (!hasRootCompose && !useEnvDir && !files.has("Dockerfile")) return null;

  const environmentFiles = new Map<string, Uint8Array>();
  const testsFiles = new Map<string, Uint8Array>();
  const environmentFileModes = new Map<string, number>();
  const testsFileModes = new Map<string, number>();

  for (const [filePath, entry] of files) {
    if (filePath.startsWith("tests/")) {
      const rel = filePath.slice("tests/".length);
      if (rel) {
        testsFiles.set(rel, entry.content);
        testsFileModes.set(rel, entry.mode);
      }
    } else if (filePath.startsWith("solution/")) {
      continue;
    } else if (useEnvDir) {
      if (filePath.startsWith("environment/")) {
        const rel = filePath.slice("environment/".length);
        if (rel) {
          environmentFiles.set(rel, entry.content);
          environmentFileModes.set(rel, entry.mode);
        }
      }
    } else {
      environmentFiles.set(filePath, entry.content);
      environmentFileModes.set(filePath, entry.mode);
    }
  }

  const composeName = hasEnvCompose ?? hasRootCompose ?? null;
  const composeBytes = composeName
    ? environmentFiles.get(composeName)
    : undefined;
  const composeYaml = composeBytes
    ? Buffer.from(composeBytes).toString("utf8")
    : null;
  const requiresCompose = composeYaml !== null;

  const instructionEntry =
    files.get("instruction.md") ?? files.get("README.md");
  const instruction = instructionEntry
    ? Buffer.from(instructionEntry.content).toString("utf8")
    : `Complete the task in sandbox '${fallbackName}'.`;

  const cpus = parsePositiveNumber(defaultSpec.cpus ?? defaultSpec.cpu, 2);
  const memoryMb = parseMemoryMb(defaultSpec.memory_mb, 2048);
  const diskMb = parseMemoryMb(defaultSpec.disk_mb, 10240);
  const shmSizeMb =
    defaultSpec.shm_size_mb !== undefined
      ? parseMemoryMb(defaultSpec.shm_size_mb, 64)
      : null;
  const timeoutS = parsePositiveNumber(defaultSpec.timeout_s, 600);
  const image =
    typeof defaultSpec.image === "string" && defaultSpec.image.trim()
      ? defaultSpec.image.trim()
      : null;

  return {
    meta: {
      name: fallbackName,
      instruction_summary: summarizeInstruction(instruction),
      timeout_s: timeoutS,
      cpus,
      memory_mb: memoryMb,
      requires_compose: requiresCompose,
    },
    runtime: {
      name: fallbackName,
      instruction,
      agentTimeoutS: timeoutS,
      verifierTimeoutS: 300,
      cpus,
      memoryMb,
      diskMb,
      shmSizeMb,
      gpu: 0,
      network: resolveNetwork(defaultSpec.network, false),
      egressAllowlist: Array.isArray(defaultSpec.egress_allowlist)
        ? defaultSpec.egress_allowlist.map(String)
        : [],
      env: mergeEnvVars(asRecord(defaultSpec.env)),
      workdir: resolveWorkdir(undefined, defaultSpec.workdir, environmentFiles),
      image,
      dockerfilePath:
        !image && !requiresCompose && environmentFiles.has("Dockerfile")
          ? "Dockerfile"
          : null,
      composeYaml,
      primaryService: composeYaml
        ? detectComposePrimaryService(composeYaml)
        : null,
      requiresCompose,
      environmentFiles,
      testsFiles,
      environmentFileModes,
      testsFileModes,
    },
  };
};

/**
 * Inspects a `.tar.gz` environment bundle asynchronously to derive its format,
 * task metadata (strictly excluding `tests/` and `solution/`), Compose usage,
 * and SHA-256 / byte length.
 */
export const inspectEnvironmentBundle = async (
  input: ArchiveInput,
  options: {
    name: string;
    format?: EnvironmentFormat | undefined;
    defaultSpec?: Record<string, unknown> | undefined;
  },
): Promise<InspectedBundle> => {
  const {
    files: rawFiles,
    sha256,
    compressedBytes,
  } = await parseTarGzWithMeta(input);
  const files = stripSingleWrapper(rawFiles);
  const defaultSpec = options.defaultSpec ?? {};

  const harborPrefixes = discoverHarborTaskPrefixes(files);
  if (harborPrefixes.length > 0 && options.format !== "sandbox") {
    const tasksMeta: EnvironmentTaskMeta[] = [];
    let requiresCompose = false;

    for (const prefix of harborPrefixes) {
      const built = buildHarborRuntimeTask(
        files,
        prefix,
        defaultSpec,
        options.name,
      );
      tasksMeta.push(built.meta);
      if (built.meta.requires_compose) requiresCompose = true;
    }

    return {
      format: "harbor",
      taskCount: tasksMeta.length,
      tasksMeta,
      requiresCompose,
      bundleSha256: sha256,
      bundleBytes: compressedBytes,
    };
  }

  if (options.format === "harbor") {
    throw bundleError(
      "Bundle does not contain any Harbor task directory (expected task.toml and instruction.md).",
    );
  }

  const sandbox = buildSandboxRuntimeTask(files, defaultSpec, options.name);
  if (sandbox) {
    return {
      format: "sandbox",
      taskCount: 1,
      tasksMeta: [sandbox.meta],
      requiresCompose: sandbox.meta.requires_compose,
      bundleSha256: sha256,
      bundleBytes: compressedBytes,
    };
  }

  throw bundleError(
    "Bundle must contain either Harbor task directories (task.toml + instruction.md) or a Dockerfile / docker-compose.yaml.",
  );
};

/**
 * Extracts runtime task definitions for the eval worker, keeping `environment/`
 * strictly separated from held-back `tests/` and never exposing `solution/`.
 */
export const extractRuntimeTasks = async (
  input: ArchiveInput,
  options: {
    name: string;
    defaultSpec?: Record<string, unknown> | undefined;
  },
): Promise<RuntimeEnvironmentTask[]> => {
  const rawFiles = await parseTarGz(input);
  const files = stripSingleWrapper(rawFiles);
  const defaultSpec = options.defaultSpec ?? {};

  const harborPrefixes = discoverHarborTaskPrefixes(files);
  if (harborPrefixes.length > 0) {
    return harborPrefixes.map(
      (prefix) =>
        buildHarborRuntimeTask(files, prefix, defaultSpec, options.name)
          .runtime,
    );
  }

  const sandbox = buildSandboxRuntimeTask(files, defaultSpec, options.name);
  if (sandbox) return [sandbox.runtime];

  throw bundleError(
    "Environment bundle contains no runnable Harbor or Sandbox tasks.",
  );
};
