import path from "node:path";
import { gunzipSync, gzipSync } from "node:zlib";

import type {
  EnvironmentFormat,
  EnvironmentTaskMeta,
} from "../contracts/environments.js";
import { invalid } from "../errors.js";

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

export interface ParsedTarEntry {
  path: string;
  content: Uint8Array;
  mode: number;
}

export interface InspectedBundle {
  format: EnvironmentFormat;
  taskCount: number;
  tasksMeta: EnvironmentTaskMeta[];
  requiresCompose: boolean;
}

export interface RuntimeEnvironmentTask {
  name: string;
  instruction: string;
  agentTimeoutS: number;
  verifierTimeoutS: number;
  cpus: number;
  memoryMb: number;
  diskMb: number;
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
  /** Files strictly from `environment/` (never `tests/` or `solution/`). */
  environmentFiles: Map<string, Uint8Array>;
  /** Held-back verifier files strictly from `tests/`. */
  testsFiles: Map<string, Uint8Array>;
}

const bundleError = (detail: string) =>
  invalid("invalid_environment_bundle", detail);

const readAscii = (buf: Uint8Array, start: number, len: number): string => {
  let end = start + len;
  for (let i = start; i < start + len; i += 1) {
    if (buf[i] === 0) {
      end = i;
      break;
    }
  }

  return Buffer.from(buf.subarray(start, end)).toString("utf8");
};

const readOctal = (buf: Uint8Array, start: number, len: number): number => {
  const first = buf[start];
  if (first !== undefined && (first & 0x80) !== 0) {
    let val = 0;
    for (let i = start + 1; i < start + len; i += 1) {
      val = val * 256 + (buf[i] ?? 0);
    }

    return val;
  }

  const raw = readAscii(buf, start, len).trim();
  if (!raw) return 0;
  const parsed = Number.parseInt(raw, 8);
  if (!Number.isFinite(parsed) || parsed < 0) {
    throw bundleError(`Invalid octal header field '${raw}' in tar archive.`);
  }

  return parsed;
};

const parsePaxRecords = (data: Uint8Array): Record<string, string> => {
  const text = Buffer.from(data).toString("utf8");
  const out: Record<string, string> = {};
  let idx = 0;

  while (idx < text.length) {
    const space = text.indexOf(" ", idx);
    if (space === -1) break;
    const len = Number.parseInt(text.slice(idx, space), 10);
    if (!Number.isFinite(len) || len <= 0) break;
    const record = text.slice(space + 1, idx + len);
    const eq = record.indexOf("=");
    if (eq !== -1) {
      const key = record.slice(0, eq);
      const val = record.slice(eq + 1).replace(/\n$/, "");
      out[key] = val;
    }
    idx += len;
  }

  return out;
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

  const rawParts = rawPath.split("/");
  const clean: string[] = [];
  for (const part of rawParts) {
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

const isZeroBlock = (buf: Uint8Array, offset: number): boolean => {
  for (let i = offset; i < offset + 512; i += 1) {
    if (buf[i] !== 0) return false;
  }

  return true;
};

/**
 * Safely gunzips and parses a `.tar.gz` bundle in memory, rejecting traversal,
 * escaping symlinks/hardlinks, special device files, and zip bombs.
 */
export const parseTarGz = (
  gzipBytes: Uint8Array,
): Map<string, ParsedTarEntry> => {
  if (gzipBytes.byteLength === 0) {
    throw bundleError("Bundle archive is empty.");
  }
  if (gzipBytes.byteLength > MAX_ENV_BUNDLE_BYTES) {
    throw bundleError(
      `Bundle archive (${gzipBytes.byteLength} bytes) exceeds the ${MAX_ENV_BUNDLE_BYTES} byte limit.`,
    );
  }

  let tar: Buffer;
  try {
    tar = gunzipSync(gzipBytes, {
      maxOutputLength: MAX_ENV_UNCOMPRESSED_BYTES,
    });
  } catch (error) {
    const code = (error as NodeJS.ErrnoException | undefined)?.code;
    if (code === "ERR_BUFFER_TOO_LARGE") {
      throw bundleError(
        `Decompressed bundle exceeds the ${MAX_ENV_UNCOMPRESSED_BYTES} byte safety limit.`,
      );
    }
    throw bundleError(
      `Invalid gzip archive: ${error instanceof Error ? error.message : String(error)}`,
    );
  }

  const files = new Map<string, ParsedTarEntry>();
  let offset = 0;
  let entryCount = 0;
  let totalFileBytes = 0;
  let paxNext: Record<string, string> | null = null;
  let gnuLongName: string | null = null;
  let gnuLongLink: string | null = null;

  while (offset + 512 <= tar.length) {
    if (isZeroBlock(tar, offset)) {
      offset += 512;
      continue;
    }

    const header = tar.subarray(offset, offset + 512);
    offset += 512;

    const rawName = readAscii(header, 0, 100);
    const mode = readOctal(header, 100, 8);
    const headerSize = readOctal(header, 124, 12);
    const typeFlagByte = header[156] ?? 0;
    const typeFlag =
      typeFlagByte === 0 ? "0" : String.fromCharCode(typeFlagByte);
    const rawLinkName = readAscii(header, 157, 100);
    const prefix = readAscii(header, 345, 155);

    const paxSize = paxNext?.size ? Number(paxNext.size) : undefined;
    const size =
      paxSize !== undefined && Number.isFinite(paxSize) && paxSize >= 0
        ? paxSize
        : headerSize;

    if (offset + size > tar.length) {
      throw bundleError("Truncated tar archive: entry extends past EOF.");
    }

    const payload = tar.subarray(offset, offset + size);
    const padded = Math.ceil(size / 512) * 512;
    offset += padded;

    if (typeFlag === "x") {
      paxNext = parsePaxRecords(payload);
      continue;
    }
    if (typeFlag === "g") {
      continue;
    }
    if (typeFlag === "L") {
      gnuLongName = Buffer.from(payload).toString("utf8").replace(/\0+$/, "");
      continue;
    }
    if (typeFlag === "K") {
      gnuLongLink = Buffer.from(payload).toString("utf8").replace(/\0+$/, "");
      continue;
    }

    const fullRawName =
      paxNext?.path ??
      gnuLongName ??
      (prefix ? `${prefix}/${rawName}` : rawName);
    const fullLinkName = paxNext?.linkpath ?? gnuLongLink ?? rawLinkName;
    paxNext = null;
    gnuLongName = null;
    gnuLongLink = null;

    entryCount += 1;
    if (entryCount > MAX_ENV_ENTRIES) {
      throw bundleError(
        `Archive exceeds maximum entry count (${MAX_ENV_ENTRIES}).`,
      );
    }

    const cleanPath = validateArchivePath(fullRawName);

    if (typeFlag === "3" || typeFlag === "4" || typeFlag === "6") {
      throw bundleError(
        `Archive entry '${fullRawName}' has forbidden special file type '${typeFlag}'.`,
      );
    }

    if (typeFlag === "1" || typeFlag === "2") {
      validateLinkTarget(cleanPath || ".", fullLinkName);
      continue;
    }

    if (typeFlag === "5") {
      continue;
    }

    if (typeFlag !== "0") {
      continue;
    }

    if (!cleanPath) {
      continue;
    }

    totalFileBytes += size;
    if (totalFileBytes > MAX_ENV_UNCOMPRESSED_BYTES) {
      throw bundleError(
        `Archive file contents exceed ${MAX_ENV_UNCOMPRESSED_BYTES} byte limit.`,
      );
    }

    files.set(cleanPath, {
      path: cleanPath,
      content: Uint8Array.from(payload),
      mode: mode || 0o644,
    });
  }

  return files;
};

const writeOctal = (
  buf: Buffer,
  offset: number,
  length: number,
  value: number,
): void => {
  const octal = Math.max(0, Math.floor(value))
    .toString(8)
    .padStart(length - 1, "0");
  buf.write(octal.slice(-(length - 1)), offset, length - 1, "ascii");
  buf[offset + length - 1] = 0;
};

const makeTarHeader = (
  name: string,
  size: number,
  typeFlag: string,
  mode: number,
): Buffer => {
  const header = Buffer.alloc(512, 0);
  header.write(name.slice(0, 100), 0, 100, "utf8");
  writeOctal(header, 100, 8, mode);
  writeOctal(header, 108, 8, 0);
  writeOctal(header, 116, 8, 0);
  writeOctal(header, 124, 12, size);
  writeOctal(header, 136, 12, 0);
  header.fill(0x20, 148, 156);
  header.write(typeFlag, 156, 1, "ascii");
  header.write("ustar", 257, 5, "ascii");
  header.write("00", 263, 2, "ascii");

  let sum = 0;
  for (let i = 0; i < 512; i += 1) {
    sum += header[i] ?? 0;
  }
  const chk = sum.toString(8).padStart(6, "0");
  header.write(chk, 148, 6, "ascii");
  header[154] = 0;
  header[155] = 0x20;

  return header;
};

const makePaxRecord = (key: string, value: string): Buffer => {
  const suffix = ` ${key}=${value}\n`;
  let len = Buffer.byteLength(suffix, "utf8") + 1;
  while (true) {
    const line = `${len}${suffix}`;
    const bytes = Buffer.byteLength(line, "utf8");
    if (bytes === len) return Buffer.from(line, "utf8");
    len = bytes;
  }
};

/** Deterministic `.tar.gz` packer (POSIX ustar + PAX long paths). */
export const packTarGz = (files: ReadonlyMap<string, Uint8Array>): Buffer => {
  const chunks: Buffer[] = [];
  const sortedPaths = [...files.keys()].sort((a, b) =>
    a < b ? -1 : a > b ? 1 : 0,
  );

  for (const relPath of sortedPaths) {
    const content = files.get(relPath);
    if (!content) continue;
    const clean = validateArchivePath(relPath);
    if (!clean) continue;

    const pathBytes = Buffer.byteLength(clean, "utf8");
    if (pathBytes > 100) {
      const paxPayload = makePaxRecord("path", clean);
      chunks.push(makeTarHeader("PaxHeader", paxPayload.length, "x", 0o644));
      chunks.push(paxPayload);
      const paxPad = (512 - (paxPayload.length % 512)) % 512;
      if (paxPad > 0) chunks.push(Buffer.alloc(paxPad, 0));
    }

    const mode = clean.endsWith(".sh") ? 0o755 : 0o644;
    chunks.push(makeTarHeader(clean, content.byteLength, "0", mode));
    chunks.push(Buffer.from(content));
    const pad = (512 - (content.byteLength % 512)) % 512;
    if (pad > 0) chunks.push(Buffer.alloc(pad, 0));
  }

  chunks.push(Buffer.alloc(1024, 0));

  return gzipSync(Buffer.concat(chunks));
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
    if (nextPath) {
      unwrapped.set(nextPath, { ...entry, path: nextPath });
    }
  }

  // Only unwrap when the wrapped folder itself IS a Harbor task or sandbox root,
  // or contains nested Harbor tasks.
  const hasRootHarbor =
    unwrapped.has("task.toml") && unwrapped.has("instruction.md");
  const hasRootSandbox =
    unwrapped.has("Dockerfile") ||
    unwrapped.has("environment/Dockerfile") ||
    COMPOSE_FILENAMES.some(
      (f) => unwrapped.has(f) || unwrapped.has(`environment/${f}`),
    );
  const hasNestedHarbor = discoverHarborTaskPrefixes(unwrapped).length > 0;

  return hasRootHarbor || hasRootSandbox || hasNestedHarbor ? unwrapped : files;
};

const discoverHarborTaskPrefixes = (
  files: ReadonlyMap<string, ParsedTarEntry>,
): string[] => {
  if (files.has("task.toml") && files.has("instruction.md")) {
    return [""];
  }

  const tomlDirs = new Set<string>();
  const instDirs = new Set<string>();
  for (const key of files.keys()) {
    const parts = key.split("/");
    const base = parts.at(-1);
    const depth = parts.length - 1;
    if (depth < 1 || depth > 3) continue;
    const dir = parts.slice(0, -1).join("/");
    if (base === "task.toml") tomlDirs.add(dir);
    if (base === "instruction.md") instDirs.add(dir);
  }

  const found: string[] = [];
  for (const dir of tomlDirs) {
    if (instDirs.has(dir)) found.push(dir);
  }

  return found.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
};

const parseTomlValue = (raw: string): unknown => {
  const trimmed = raw.trim();
  if (!trimmed) return "";

  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
    (trimmed.startsWith("'") && trimmed.endsWith("'"))
  ) {
    const inner = trimmed.slice(1, -1);
    return trimmed.startsWith('"')
      ? inner
          .replace(/\\n/g, "\n")
          .replace(/\\t/g, "\t")
          .replace(/\\"/g, '"')
          .replace(/\\\\/g, "\\")
      : inner;
  }

  if (trimmed === "true") return true;
  if (trimmed === "false") return false;

  if (/^-?\d+(\.\d+)?$/.test(trimmed)) {
    return Number(trimmed);
  }

  if (trimmed.startsWith("[") && trimmed.endsWith("]")) {
    const inner = trimmed.slice(1, -1).trim();
    if (!inner) return [];
    return inner.split(",").map((part) => parseTomlValue(part));
  }

  return trimmed;
};

const stripTomlComment = (line: string): string => {
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === "'" && !inDouble) inSingle = !inSingle;
    else if (ch === '"' && !inSingle && line[i - 1] !== "\\") {
      inDouble = !inDouble;
    } else if (ch === "#" && !inSingle && !inDouble) {
      return line.slice(0, i);
    }
  }

  return line;
};

/** Lightweight TOML parser covering Harbor `task.toml` sections and key/values. */
export const parseSimpleToml = (
  text: string,
): Record<string, Record<string, unknown>> => {
  const root: Record<string, Record<string, unknown>> = { _root: {} };
  let current = root._root as Record<string, unknown>;

  for (const rawLine of text.split(/\r?\n/)) {
    const line = stripTomlComment(rawLine).trim();
    if (!line) continue;

    if (line.startsWith("[") && line.endsWith("]")) {
      const section = line.slice(1, -1).trim();
      if (!section) continue;
      const existing = root[section] ?? {};
      root[section] = existing;
      current = existing;
      continue;
    }

    const eq = line.indexOf("=");
    if (eq === -1) continue;
    const rawKey = line
      .slice(0, eq)
      .trim()
      .replace(/^["']|["']$/g, "");
    const rawVal = line.slice(eq + 1).trim();
    if (!rawKey) continue;
    current[rawKey] = parseTomlValue(rawVal);
  }

  return root;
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
  if (collapsed.length <= INSTRUCTION_SUMMARY_MAX) return collapsed;

  return `${collapsed.slice(0, INSTRUCTION_SUMMARY_MAX - 1)}…`;
};

const detectDockerfileWorkdir = (dockerfileText: string): string | null => {
  const re = /^\s*WORKDIR\s+([^\s#]+)/gim;
  let last: string | null = null;
  for (const match of dockerfileText.matchAll(re)) {
    const candidate = (match[1] ?? "").trim().replace(/^["']|["']$/g, "");
    if (candidate.startsWith("/")) last = candidate;
  }

  return last;
};

const PREFERRED_PRIMARY_SERVICES = ["main", "client", "app"] as const;

export const detectComposePrimaryService = (
  composeYaml: string,
): string | null => {
  const services: string[] = [];
  let inServices = false;
  let serviceIndent: number | null = null;

  for (const rawLine of composeYaml.split(/\r?\n/)) {
    const stripped = rawLine.trim();
    if (!stripped || stripped.startsWith("#")) continue;
    const indent = rawLine.length - rawLine.trimStart().length;

    if (!inServices) {
      if (indent === 0 && /^(['"]?)services\1\s*:/.test(stripped)) {
        inServices = true;
      }
      continue;
    }

    if (indent === 0) break;
    if (serviceIndent === null) serviceIndent = indent;
    if (indent === serviceIndent) {
      const m = /^([ \t]+)(['"]?)([A-Za-z0-9._-]+)\2\s*:/.exec(rawLine);
      if (m?.[3]) services.push(m[3]);
    }
  }

  if (services.length === 0) return null;
  for (const preferred of PREFERRED_PRIMARY_SERVICES) {
    if (services.includes(preferred)) return preferred;
  }

  return services[0] ?? null;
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

  const parsed = parseSimpleToml(
    Buffer.from(tomlEntry.content).toString("utf8"),
  );
  const metaCfg = parsed.metadata ?? {};
  const agentCfg = parsed.agent ?? {};
  const verifierCfg = parsed.verifier ?? {};
  const envCfg = parsed.environment ?? {};
  const envVarsCfg = parsed["environment.env"] ?? {};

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

  const allowInternet = envCfg.allow_internet === true;
  const specNetwork =
    defaultSpec.network === "full" ||
    defaultSpec.network === "egress_allowlist" ||
    defaultSpec.network === "none"
      ? defaultSpec.network
      : allowInternet
        ? "full"
        : "none";

  const envPrefix = prefixPath(taskPrefix, "environment/");
  const testsPrefix = prefixPath(taskPrefix, "tests/");

  // Strictly extract ONLY `environment/` for sandbox startup (never `tests/` or `solution/`).
  const environmentFiles = new Map<string, Uint8Array>();
  const testsFiles = new Map<string, Uint8Array>();

  for (const [filePath, entry] of files) {
    if (filePath.startsWith(envPrefix)) {
      const rel = filePath.slice(envPrefix.length);
      if (rel) environmentFiles.set(rel, entry.content);
    } else if (filePath.startsWith(testsPrefix)) {
      const rel = filePath.slice(testsPrefix.length);
      if (rel) testsFiles.set(rel, entry.content);
    }
  }

  let composeYaml: string | null = null;
  for (const candidate of COMPOSE_FILENAMES) {
    const found = environmentFiles.get(candidate);
    if (found) {
      composeYaml = Buffer.from(found).toString("utf8");
      break;
    }
  }

  const hasDockerfile = environmentFiles.has("Dockerfile");
  const rawImage = envCfg.docker_image ?? envCfg.image ?? defaultSpec.image;
  const image =
    typeof rawImage === "string" && rawImage.trim() ? rawImage.trim() : null;
  const requiresCompose = composeYaml !== null;
  const dockerfilePath =
    !image && !requiresCompose && hasDockerfile ? "Dockerfile" : null;

  const primaryService =
    typeof envCfg.primary_service === "string" && envCfg.primary_service.trim()
      ? envCfg.primary_service.trim()
      : composeYaml
        ? detectComposePrimaryService(composeYaml)
        : null;

  let workdir =
    typeof envCfg.workdir === "string" && envCfg.workdir.trim().startsWith("/")
      ? envCfg.workdir.trim()
      : typeof defaultSpec.workdir === "string" &&
          defaultSpec.workdir.trim().startsWith("/")
        ? defaultSpec.workdir.trim()
        : "";
  if (!workdir && hasDockerfile) {
    const dfBytes = environmentFiles.get("Dockerfile");
    if (dfBytes) {
      workdir =
        detectDockerfileWorkdir(Buffer.from(dfBytes).toString("utf8")) ?? "";
    }
  }
  if (!workdir) workdir = "/workspace";

  const envVars: Record<string, string> = {};
  if (defaultSpec.env && typeof defaultSpec.env === "object") {
    for (const [k, v] of Object.entries(
      defaultSpec.env as Record<string, unknown>,
    )) {
      envVars[k] = String(v);
    }
  }
  for (const [k, v] of Object.entries(envVarsCfg)) {
    envVars[k] = String(v);
  }

  const egressAllowlist = Array.isArray(defaultSpec.egress_allowlist)
    ? defaultSpec.egress_allowlist.map(String)
    : [];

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
      gpu,
      network: specNetwork,
      egressAllowlist,
      env: envVars,
      workdir,
      image,
      dockerfilePath,
      composeYaml,
      primaryService,
      requiresCompose,
      environmentFiles,
      testsFiles,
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
  const hasRootDockerfile = files.has("Dockerfile");
  const hasEnvDockerfile = files.has("environment/Dockerfile");

  if (
    !hasRootCompose &&
    !hasEnvCompose &&
    !hasRootDockerfile &&
    !hasEnvDockerfile
  ) {
    return null;
  }

  const useEnvDir = Boolean(hasEnvCompose || hasEnvDockerfile);
  const environmentFiles = new Map<string, Uint8Array>();
  const testsFiles = new Map<string, Uint8Array>();

  for (const [filePath, entry] of files) {
    if (filePath.startsWith("tests/")) {
      const rel = filePath.slice("tests/".length);
      if (rel) testsFiles.set(rel, entry.content);
      continue;
    }
    if (filePath.startsWith("solution/")) {
      continue;
    }
    if (useEnvDir) {
      if (filePath.startsWith("environment/")) {
        const rel = filePath.slice("environment/".length);
        if (rel) environmentFiles.set(rel, entry.content);
      }
    } else {
      environmentFiles.set(filePath, entry.content);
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
  const timeoutS = parsePositiveNumber(defaultSpec.timeout_s, 600);

  let workdir =
    typeof defaultSpec.workdir === "string" &&
    defaultSpec.workdir.trim().startsWith("/")
      ? defaultSpec.workdir.trim()
      : "";
  if (!workdir && environmentFiles.has("Dockerfile")) {
    const df = environmentFiles.get("Dockerfile");
    if (df) {
      workdir = detectDockerfileWorkdir(Buffer.from(df).toString("utf8")) ?? "";
    }
  }
  if (!workdir) workdir = "/workspace";

  const image =
    typeof defaultSpec.image === "string" && defaultSpec.image.trim()
      ? defaultSpec.image.trim()
      : null;

  const network =
    defaultSpec.network === "full" ||
    defaultSpec.network === "egress_allowlist" ||
    defaultSpec.network === "none"
      ? defaultSpec.network
      : "none";

  const envVars: Record<string, string> = {};
  if (defaultSpec.env && typeof defaultSpec.env === "object") {
    for (const [k, v] of Object.entries(
      defaultSpec.env as Record<string, unknown>,
    )) {
      envVars[k] = String(v);
    }
  }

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
      gpu: 0,
      network,
      egressAllowlist: Array.isArray(defaultSpec.egress_allowlist)
        ? defaultSpec.egress_allowlist.map(String)
        : [],
      env: envVars,
      workdir,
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
    },
  };
};

/**
 * Inspects a `.tar.gz` environment bundle to derive its format, task metadata
 * (strictly excluding `tests/` and `solution/` contents), and Compose usage.
 */
export const inspectEnvironmentBundle = (
  gzipBytes: Uint8Array,
  options: {
    name: string;
    format?: EnvironmentFormat | undefined;
    defaultSpec?: Record<string, unknown> | undefined;
  },
): InspectedBundle => {
  const rawFiles = parseTarGz(gzipBytes);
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
export const extractRuntimeTasks = (
  gzipBytes: Uint8Array,
  options: {
    name: string;
    defaultSpec?: Record<string, unknown> | undefined;
  },
): RuntimeEnvironmentTask[] => {
  const rawFiles = parseTarGz(gzipBytes);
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
