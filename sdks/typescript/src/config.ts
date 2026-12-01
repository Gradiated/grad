import { GradError, readEnv } from "./transport.js";
import { GradUsageError } from "./errors.js";

export const DEFAULT_BASE_URL = "https://api.gradiated.com";
export const DEFAULT_OAUTH_CLIENT_ID = "grad-cli";
export const OAUTH_REFRESH_LEEWAY_MS = 60_000;
const OAUTH_LOCK_STALE_MS = 30_000;
const OAUTH_LOCK_TIMEOUT_MS = 60_000;

export interface ProfileConfig {
  baseURL?: string | undefined;
  apiKey?: string | undefined;
  accessToken?: string | undefined;
  refreshToken?: string | undefined;
  expiresAt?: string | undefined;
  tokenEndpoint?: string | undefined;
  revocationEndpoint?: string | undefined;
  oauthClientId?: string | undefined;
  oauthResource?: string | undefined;
  oauthScope?: string | undefined;
}

export interface OAuthTokenUpdate {
  accessToken: string;
  refreshToken?: string | undefined;
  expiresAt?: string | undefined;
  oauthScope?: string | undefined;
}

const isNode = (): boolean =>
  typeof (globalThis as { process?: { versions?: { node?: string } } }).process?.versions?.node === "string";

const optStr = (value: unknown): string | undefined => {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  return trimmed === "" ? undefined : trimmed;
};

/** `$XDG_CONFIG_HOME/gradiated/config.json`, else `~/.config/gradiated/config.json` (written by `grad login`). */
export const defaultConfigPath = (): string | undefined => {
  const xdg = readEnv("XDG_CONFIG_HOME");
  if (xdg) return `${xdg.replace(/\/+$/, "")}/gradiated/config.json`;
  const home = readEnv("HOME") ?? readEnv("USERPROFILE");
  return home ? `${home.replace(/[\\/]+$/, "")}/.config/gradiated/config.json` : undefined;
};

/** True when an OAuth access token is missing, has an unparseable expiry, or expires within `leewayMs` (default 60 s). */
export const oauthNeedsRefresh = (
  accessToken: string | undefined,
  expiresAt: string | undefined,
  nowMs: number = Date.now(),
  leewayMs: number = OAUTH_REFRESH_LEEWAY_MS,
): boolean => {
  if (!accessToken || accessToken.trim() === "") return true;
  if (!expiresAt || expiresAt.trim() === "") return true;
  const parsed = Date.parse(expiresAt);
  if (Number.isNaN(parsed)) return true;
  return parsed <= nowMs + leewayMs;
};

/**
 * Reads one profile from the CLI config file. Missing file -> undefined; a
 * malformed file is an error (so a typo never silently drops credentials).
 * Node only: in a browser there is no config file.
 */
export const loadProfile = async (
  path: string | undefined,
  profile: string,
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
  const profiles = (parsed as { profiles?: Record<string, unknown> } | null)?.profiles;
  const entry = profiles?.[profile];
  if (entry === undefined) return undefined;
  if (typeof entry !== "object" || entry === null) {
    throw new GradUsageError(`Profile '${profile}' in ${path} must be an object.`, "config_invalid");
  }
  const record = entry as Record<string, unknown>;
  const baseURL = optStr(record.base_url);
  const apiKey = optStr(record.api_key);
  const accessToken = optStr(record.access_token);
  const refreshToken = optStr(record.refresh_token);
  const expiresAt = optStr(record.expires_at);
  const tokenEndpoint = optStr(record.token_endpoint);
  const revocationEndpoint = optStr(record.revocation_endpoint);
  const oauthClientId = optStr(record.oauth_client_id);
  const oauthResource = optStr(record.oauth_resource);
  const oauthScope = optStr(record.oauth_scope);
  return {
    ...(baseURL !== undefined ? { baseURL } : {}),
    ...(apiKey !== undefined ? { apiKey } : {}),
    ...(accessToken !== undefined ? { accessToken } : {}),
    ...(refreshToken !== undefined ? { refreshToken } : {}),
    ...(expiresAt !== undefined ? { expiresAt } : {}),
    ...(tokenEndpoint !== undefined ? { tokenEndpoint } : {}),
    ...(revocationEndpoint !== undefined ? { revocationEndpoint } : {}),
    ...(oauthClientId !== undefined ? { oauthClientId } : {}),
    ...(oauthResource !== undefined ? { oauthResource } : {}),
    ...(oauthScope !== undefined ? { oauthScope } : {}),
  };
};

const isPidAlive = (pid: number): boolean => {
  const proc = (globalThis as { process?: { kill?: (p: number, sig: number) => void } }).process;
  if (!proc?.kill || !Number.isInteger(pid) || pid <= 0) return true;
  try {
    proc.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as { code?: string }).code !== "ESRCH";
  }
};

/**
 * Runs `fn` while holding an exclusive cross-process sibling lockfile next to
 * `path` (`<path>.refresh.lock`, mode 0600, atomic `O_CREAT|O_EXCL`). Recovers
 * locks left by dead PIDs or older than 30 s. No-op outside Node.
 */
export const withOAuthConfigLock = async <T>(
  path: string | undefined,
  fn: () => Promise<T>,
): Promise<T> => {
  if (!path || !isNode()) return fn();
  const fs = await import("node:fs/promises");
  const nodePath = await import("node:path");

  const dir = nodePath.dirname(path);
  await fs.mkdir(dir, { recursive: true, mode: 0o700 });

  const lockPath = `${path}.refresh.lock`;
  const pid = (globalThis as { process?: { pid?: number } }).process?.pid ?? 0;
  const deadline = Date.now() + OAUTH_LOCK_TIMEOUT_MS;
  let handle: Awaited<ReturnType<typeof fs.open>> | undefined;

  while (handle === undefined) {
    try {
      handle = await fs.open(lockPath, "wx", 0o600);
      await handle.writeFile(JSON.stringify({ pid, createdAt: Date.now() }), "utf8");
      await handle.sync().catch(() => undefined);
    } catch (error) {
      if ((error as { code?: string }).code !== "EEXIST") {
        throw new GradUsageError(
          `Could not lock ${lockPath}: ${(error as Error).message}`,
          "config_unwritable",
        );
      }
      if (Date.now() >= deadline) {
        throw new GradUsageError(
          `Timed out waiting for OAuth refresh lock ${lockPath}.`,
          "config_locked",
        );
      }
      let stale = false;
      try {
        const [raw, stat] = await Promise.all([fs.readFile(lockPath, "utf8"), fs.stat(lockPath)]);
        const ageMs = Date.now() - stat.mtimeMs;
        if (ageMs >= OAUTH_LOCK_STALE_MS) {
          stale = true;
        } else if (raw.trim() !== "") {
          const parsed = JSON.parse(raw) as { pid?: unknown };
          if (typeof parsed.pid === "number" && !isPidAlive(parsed.pid)) {
            stale = true;
          }
        }
      } catch {
        // Lock disappeared or is mid-write; retry after a short pause.
      }
      if (stale) {
        await fs.unlink(lockPath).catch(() => undefined);
        continue;
      }
      await new Promise((resolve) => setTimeout(resolve, 25));
    }
  }

  try {
    return await fn();
  } finally {
    await handle.close().catch(() => undefined);
    await fs.unlink(lockPath).catch(() => undefined);
  }
};

/**
 * Atomically updates a profile's OAuth tokens in `path` with mode 0600,
 * preserving unrelated top-level keys, other profiles, and extra profile fields.
 * No-op outside Node.
 */
export const saveOAuthTokens = async (
  path: string | undefined,
  profile: string,
  update: OAuthTokenUpdate,
): Promise<void> => {
  if (!path || !isNode()) return;
  const fs = await import("node:fs/promises");
  const nodePath = await import("node:path");
  const crypto = await import("node:crypto");

  let root: Record<string, unknown> = {};
  try {
    const raw = await fs.readFile(path, "utf8");
    if (raw.trim() !== "") {
      const loaded = JSON.parse(raw) as unknown;
      if (typeof loaded === "object" && loaded !== null && !Array.isArray(loaded)) {
        root = loaded as Record<string, unknown>;
      }
    }
  } catch (error) {
    if ((error as { code?: string }).code !== "ENOENT") {
      throw new GradUsageError(
        `Could not reload ${path} before saving refreshed OAuth token: ${(error as Error).message}`,
        "config_unreadable",
      );
    }
  }

  const profiles: Record<string, unknown> =
    typeof root.profiles === "object" && root.profiles !== null && !Array.isArray(root.profiles)
      ? { ...(root.profiles as Record<string, unknown>) }
      : {};
  const existing =
    typeof profiles[profile] === "object" && profiles[profile] !== null && !Array.isArray(profiles[profile])
      ? { ...(profiles[profile] as Record<string, unknown>) }
      : {};

  existing.access_token = update.accessToken;
  if (update.refreshToken) {
    existing.refresh_token = update.refreshToken;
  }
  if (update.expiresAt !== undefined) {
    existing.expires_at = update.expiresAt;
  } else {
    delete existing.expires_at;
  }
  if (update.oauthScope) {
    existing.oauth_scope = update.oauthScope;
  }
  profiles[profile] = existing;
  root.profiles = profiles;

  const dir = nodePath.dirname(path);
  await fs.mkdir(dir, { recursive: true, mode: 0o700 });

  const pid = (globalThis as { process?: { pid?: number } }).process?.pid ?? 0;
  const tmp = nodePath.join(dir, `.config.json.${pid}.${crypto.randomBytes(6).toString("hex")}.tmp`);
  const payload = `${JSON.stringify(root, null, 2)}\n`;
  let handle: Awaited<ReturnType<typeof fs.open>> | undefined;
  try {
    handle = await fs.open(tmp, "wx", 0o600);
    await handle.writeFile(payload, "utf8");
    await handle.sync();
    await handle.close();
    handle = undefined;
    await fs.rename(tmp, path);
    if ((globalThis as { process?: { platform?: string } }).process?.platform !== "win32") {
      await fs.chmod(path, 0o600);
    }
  } catch (error) {
    if (handle !== undefined) await handle.close().catch(() => undefined);
    await fs.unlink(tmp).catch(() => undefined);
    throw new GradUsageError(`Could not write ${path}: ${(error as Error).message}`, "config_unwritable");
  }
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

/** The error every SDK and the CLI give when no API key is configured for a remote server. */
export const missingKeyMessage = (baseURL: string): string =>
  `No API key for ${baseURL}: run \`grad login\`, set GRADIATED_API_KEY, or export GRADIATED_PROFILE=local to use a \`grad local up\` stack.`;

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
  const trimmed = baseURL.trim().replace(/\/+$/, "");
  if (!trimmed.endsWith("/v1")) return trimmed;
  if (warn && !warned.has(trimmed)) {
    warned.add(trimmed);
    console.warn(`grad: base URL '${trimmed}' ends in /v1; the SDK adds /v1 itself, so it was dropped.`);
  }
  return trimmed.slice(0, -3);
};
