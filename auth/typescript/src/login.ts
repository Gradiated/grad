import { randomBytes } from "node:crypto";
import {
  mkdir,
  readFile,
  rename,
  rm,
  rmdir,
  stat,
  unlink,
  writeFile,
} from "node:fs/promises";

import { expiresAt, OAuthError, quiet, type TokenEndpoint } from "./client.js";

/** One resource's access token in a stored login. */
export interface StoredAccess {
  token: string;
  /** Unix seconds. */
  expiresAt: number;
}

/** A user's login: the refresh token (rotated on every use) and the access token per resource. */
export interface StoredLogin {
  refreshToken: string;
  access: Readonly<Record<string, StoredAccess>>;
}

/**
 * Where a login lives (the CLI's config file, say). `lock` runs `fn` holding
 * the store's cross-process lock, so processes sharing the login don't spend
 * each other's refresh tokens; `load` inside it re-reads what another
 * process may have written. `save` must replace the login atomically
 * (write a temporary file, then rename it): `load` runs outside the lock too.
 */
export interface LoginStore {
  load(): Promise<StoredLogin | null>;
  save(login: StoredLogin): Promise<void>;
  lock<T>(fn: () => Promise<T>): Promise<T>;
}

/** No usable login: the user runs `grad login` (again). */
export class LoginRequired extends Error {
  override readonly name = "LoginRequired";
  readonly code = "login_required";
}

export interface LoginSessionOptions {
  store: LoginStore;
  /** The token endpoint, as the login's public client. */
  endpoint: TokenEndpoint;
  now?: () => number;
  /** Seconds before `exp` an access token is refreshed (default 60). */
  leewaySeconds?: number;
}

/** Access tokens for a stored login, one per resource. */
export interface LoginSession {
  /** A valid access token (`grada_…`) for `resource`, refreshed when it is about to expire. */
  accessToken(resource: string): Promise<string>;
  /**
   * Drops the token last handed out for `resource` (after a 401, say): the
   * next call refreshes rather than reuse it, from memory or the store.
   */
  forget(resource: string): void;
}

/**
 * Per-resource access tokens over a stored login:
 *
 * - a cached token is used until `leewaySeconds` before it expires;
 * - otherwise the store is read: another process may have refreshed;
 * - otherwise, holding the store's lock, the store is read again and, if
 *   still needed, the refresh token is spent for this resource and the
 *   rotated one saved with the new access token;
 * - a refused refresh (`invalid_grant`) whose token another process rotated
 *   meanwhile (one that took no lock, within the server's 30 s reuse
 *   window) is retried once with the stored token; otherwise it is
 *   `LoginRequired`.
 */
export const createLoginSession = (
  options: LoginSessionOptions,
): LoginSession => {
  const now = options.now ?? Date.now;
  const leeway = options.leewaySeconds ?? 60;
  const memory = new Map<string, StoredAccess>();
  const inFlight = new Map<string, Promise<string>>();
  /** Tokens forgotten per resource: refused by a service, never reused. */
  const forgotten = new Map<string, string>();

  const usableFor =
    (resource: string) =>
    (access: StoredAccess | undefined): access is StoredAccess =>
      access !== undefined &&
      access.expiresAt - leeway > now() / 1000 &&
      forgotten.get(resource) !== access.token;

  const required = () =>
    new LoginRequired(
      "Not signed in, or the session expired or was revoked: run `grad login`.",
    );

  const refreshed = async (resource: string): Promise<string> => {
    const usable = usableFor(resource);
    const outside = await options.store.load();
    if (!outside) throw required();
    const stored = outside.access[resource];
    if (usable(stored)) {
      memory.set(resource, stored);
      return stored.token;
    }

    return options.store.lock(async () => {
      let login = await options.store.load();
      if (!login) throw required();
      const current = login.access[resource];
      if (usable(current)) {
        memory.set(resource, current);
        return current.token;
      }

      let response;
      try {
        response = await options.endpoint.refresh(login.refreshToken, resource);
      } catch (error) {
        if (!(error instanceof OAuthError) || error.error !== "invalid_grant") {
          throw error;
        }
        const again = await options.store.load();
        if (!again || again.refreshToken === login.refreshToken) {
          throw required();
        }
        login = again;
        const theirs = again.access[resource];
        if (usable(theirs)) {
          memory.set(resource, theirs);
          return theirs.token;
        }
        try {
          response = await options.endpoint.refresh(
            again.refreshToken,
            resource,
          );
        } catch (retryError) {
          if (
            retryError instanceof OAuthError &&
            retryError.error === "invalid_grant"
          ) {
            throw required();
          }
          throw retryError;
        }
      }

      const access = {
        token: response.accessToken,
        expiresAt: expiresAt(response, now()),
      };
      await options.store.save(
        quiet({
          refreshToken: response.refreshToken ?? login.refreshToken,
          access: { ...login.access, [resource]: access },
        }),
      );
      memory.set(resource, access);

      return access.token;
    });
  };

  return {
    accessToken: (resource) => {
      const cached = memory.get(resource);
      if (usableFor(resource)(cached)) return Promise.resolve(cached.token);
      const pending = inFlight.get(resource);
      if (pending) return pending;
      const next = refreshed(resource).finally(() => inFlight.delete(resource));
      inFlight.set(resource, next);

      return next;
    },
    forget: (resource) => {
      const handed = memory.get(resource);
      memory.delete(resource);
      if (handed) forgotten.set(resource, handed.token);
    },
  };
};

export interface LockOptions {
  /** A lock older than this is taken over (default 120 s, past any token request). */
  staleMs?: number;
  /** How long to wait for the lock (default 30 s). */
  timeoutMs?: number;
}

/** The lock directory of a config file: `<config>.lock.d`, the same in every Gradiated client. */
export const configLockDir = (configPath: string): string =>
  `${configPath}.lock.d`;

/**
 * Runs `fn` holding the lock directory `lockDir`: the cross-process lock
 * every Gradiated client takes (the CLI, and the TypeScript, Python, Go and
 * Rust libraries) around a refresh, portable and the same everywhere:
 *
 * - acquire: `mkdir` (atomic; mode 0700), then write `owner` (a random
 *   nonce, the pid and the time);
 * - wait: retry every 25-75 ms until `timeoutMs`;
 * - a lock older than `staleMs` (by the directory's mtime) is taken over by
 *   renaming it aside first (only one taker wins the rename) and removing it;
 * - release: remove `owner` and the directory, only while `owner` still
 *   holds this holder's nonce.
 */
export const withLockDir = async <T>(
  lockDir: string,
  fn: () => Promise<T>,
  options: LockOptions = {},
): Promise<T> => {
  const staleMs = options.staleMs ?? 120_000;
  const deadline = Date.now() + (options.timeoutMs ?? 30_000);
  const nonce = randomBytes(16).toString("hex");
  const owner = `${lockDir}/owner`;

  for (;;) {
    try {
      await mkdir(lockDir, { mode: 0o700 });
      await writeFile(owner, `${nonce}\n${process.pid}\n${Date.now()}\n`, {
        mode: 0o600,
      });
      break;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
    }
    try {
      const info = await stat(lockDir);
      if (Date.now() - info.mtimeMs >= staleMs) {
        const aside = `${lockDir}.stale-${nonce}`;
        await rename(lockDir, aside);
        await rm(aside, { recursive: true, force: true });
        continue;
      }
    } catch {
      // Released, or another waiter took it over: try again.
      continue;
    }
    if (Date.now() >= deadline) {
      throw new Error(`timed out waiting for the lock ${lockDir}`);
    }
    await new Promise((resolve) =>
      setTimeout(resolve, 25 + Math.random() * 50),
    );
  }

  try {
    return await fn();
  } finally {
    const held = await readFile(owner, "utf8").catch(() => "");
    if (held.startsWith(`${nonce}\n`)) {
      await unlink(owner).catch(() => undefined);
      await rmdir(lockDir).catch(() => undefined);
    }
  }
};
