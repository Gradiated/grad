import { GradError, readEnv } from "./transport.js";
import { GradUsageError } from "./errors.js";

export const DEFAULT_BASE_URL = "https://api.gradiated.com";

export interface ProfileConfig {
  baseURL?: string | undefined;
  apiKey?: string | undefined;
  login?: { profile: string; session: string };
}

const isNode = (): boolean =>
  typeof (globalThis as { process?: { versions?: { node?: string } } }).process?.versions?.node === "string";

// Lookup re-executes process.execPath with a Node script on stdin. Embedded
// runtimes can expose Node APIs while execPath starts the application itself.
export const supportsCliLogin = async (): Promise<boolean> => {
  if (!isNode() || process.release?.name !== "node" || !process.execPath) return false;
  const { electron, bun, deno, nw } = process.versions;
  if (electron || bun || deno || nw || "pkg" in process) return false;

  // Other packagers can report isSea() === false. Check their launch
  // arguments independently, including aliases used to launch the app.
  const script = process.argv?.[1];
  if (script && (script === process.execPath || (script === process.argv0 && /[\\/]/.test(script)))) return false;

  // Re-executing an arbitrary renamed binary could restart an embedded app.
  const binary = process.execPath.split(/[\\/]/).pop() ?? "";
  if (!/^node(?:js)?(?:-?v?\d+(?:\.\d+)*|-nightly|-canary)?(?:_g|-debug)?(?:\.exe)?$/i.test(binary)) return false;

  try {
    const sea = process.getBuiltinModule?.("node:sea");
    if (sea) return !sea.isSea();

    // Node 20.12–20.15 has node:sea but no getBuiltinModule. Resolve the
    // builtin at runtime so bundlers need not recognize it.
    const { isBuiltin, createRequire } = await import("node:module");
    if (isBuiltin("node:sea")) return !createRequire(process.execPath)("node:sea").isSea();
  } catch {
    return false;
  }

  return true;
};

const optStr = (value: unknown): string | undefined => {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  return trimmed === "" ? undefined : trimmed;
};

/** `$XDG_CONFIG_HOME/gradiated/config.json`, else `~/.config/gradiated/config.json` (written by `grad login`). */
export const defaultConfigPath = async (forLogin = false): Promise<string | undefined> => {
  if (!isNode()) return undefined;
  const xdg = readEnv("XDG_CONFIG_HOME");
  // An explicitly empty HOME disables the CLI's USERPROFILE fallback.
  const home = (forLogin ? process.env.HOME : readEnv("HOME")) ?? readEnv("USERPROFILE");
  if (xdg) {
    const { isAbsolute, parse } = await import("node:path");
    // Match the CLI. A Windows root without a drive or share is relative to the current drive.
    if (isAbsolute(xdg) && (process.platform !== "win32" || parse(xdg).root.length > 1)) {
      return `${xdg.replace(/\/+$/, "")}/gradiated/config.json`;
    }
  }
  return home ? `${home.replace(/[\\/]+$/, "")}/.config/gradiated/config.json` : undefined;
};

/** An explicit path may spell the CLI file differently, especially on Windows. */
export const isCliConfig = async (path: string | undefined, cliPath: string | undefined): Promise<boolean> => {
  if (!path || !cliPath) return false;
  if (path === cliPath) return true;
  const { realpath } = await import("node:fs/promises");
  try {
    return await realpath(path) === await realpath(cliPath);
  } catch {
    return false;
  }
};

/**
 * Reads one profile from the CLI config file. Missing file -> undefined; a
 * malformed file is an error (so a typo never silently drops credentials).
 * Read the server, API key and login identifier. OAuth tokens saved by `grad login`
 * belong to the CLI and are ignored. Node only: in a browser there is no config file.
 */
export const loadProfile = async (
  path: string | undefined,
  profile?: string,
): Promise<ProfileConfig | undefined> => {
  if (!path || !isNode()) return undefined;
  const fs = await import("node:fs/promises");
  let text: string;
  try {
    text = await fs.readFile(path, "utf8");
  } catch (error) {
    if ((error as { code?: string }).code === "ENOENT") return undefined;
    throw new GradUsageError(`Could not read ${path}: ${(error as Error).message}`, "config_unreadable");
  }
  if (text.trim() === "") return undefined;
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new GradUsageError(`${path} is not valid JSON; fix it or run \`grad login\` again.`, "config_invalid");
  }
  const doc = parsed as { default_profile?: unknown; profiles?: Record<string, unknown> } | null;
  const resolvedProfile = profile ?? optStr(doc?.default_profile) ?? "default";
  const profiles = doc?.profiles;
  const entry = profiles?.[resolvedProfile];
  if (entry === undefined) return undefined;
  if (typeof entry !== "object" || entry === null) {
    throw new GradUsageError(`Profile '${resolvedProfile}' in ${path} must be an object.`, "config_invalid");
  }
  const record = entry as Record<string, unknown>;
  const baseURL = optStr(record.base_url);
  const apiKey = optStr(record.api_key);
  const session = optStr(record.oauth_session_id);
  return {
    ...(baseURL !== undefined ? { baseURL } : {}),
    ...(session ? { login: { profile: resolvedProfile, session } } : {}),
    ...(apiKey !== undefined ? { apiKey } : {}),
  };
};

/** Fails fast on a base URL that can never work (no scheme, ftp://, ...). */
export const validateBaseURL = (baseURL: string): void => {
  let parsed: URL | undefined;
  try {
    parsed = new URL(baseURL);
  } catch {
    parsed = undefined;
  }
  if (!parsed || (parsed.protocol !== "http:" && parsed.protocol !== "https:")) {
    throw new GradError(`Invalid base URL '${baseURL}': it must be an absolute http(s) URL such as https://api.gradiated.com.`, {
      code: "invalid_base_url",
    });
  }
};

/** Suggest only credential sources available in this runtime. */
export const missingKeyMessage = (baseURL: string, cliAvailable: boolean): string => {
  if (cliAvailable) {
    return `No API key for ${baseURL}: run grad login, pass \`apiKey\`, set GRADIATED_API_KEY, or export GRADIATED_PROFILE=local after starting the workspace with \`grad --profile local ui --no-open\`.`;
  }
  const local = "For a local Grad stack, pass its loopback URL as `baseURL`.";
  if (!isNode() || process.versions.bun || process.versions.deno) {
    return `No API key for ${baseURL}. Set \`apiKey\` in server-side code. ${local}`;
  }
  return `No API key for ${baseURL}: pass \`apiKey\` or set GRADIATED_API_KEY. CLI login requires a recognized standalone Node.js executable such as \`node\` or \`nodejs\`. Use an API key in packaged apps or with a custom executable name. ${local}`;
};

/** True when the URL points at this machine (local stacks often run without auth). */
export const isLoopback = (baseURL: string): boolean => {
  let host: string;
  try {
    host = new URL(baseURL).hostname.replace(/^\[|\]$/g, "");
  } catch {
    return false;
  }
  return host === "localhost" || host.endsWith(".localhost") || host === "::1" || /^127\.\d+\.\d+\.\d+$/.test(host);
};

const warned = new Set<string>();

/** Strips trailing slashes and a trailing `/v1` (the SDK adds it), warning once per URL. */
export const normalizeBaseURL = (baseURL: string, warn = true): string => {
  const trimmed = baseURL.trim().replace(/^https?:/i, scheme => scheme.toLowerCase()).replace(/\/+$/, "");
  if (!trimmed.endsWith("/v1")) return trimmed;
  if (warn && !warned.has(trimmed)) {
    warned.add(trimmed);
    console.warn(`grad: base URL '${trimmed}' ends in /v1; the SDK adds /v1 itself, so it was dropped.`);
  }
  return trimmed.slice(0, -3);
};
