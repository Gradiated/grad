import { open, readFile, stat, unlink } from "node:fs/promises";

import { expiresAt, OAuthError, type TokenEndpoint } from "./client.js";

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
  /** Drops the cached token for `resource` (after a 401, say): the next call reads the store again. */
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

  const usable = (access: StoredAccess | undefined): access is StoredAccess =>
    access !== undefined && access.expiresAt - leeway > now() / 1000;

  const required = () =>
    new LoginRequired(
      "Not signed in, or the session expired or was revoked: run `grad login`.",
    );

  const refreshed = async (resource: string): Promise<string> => {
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
      await options.store.save({
        refreshToken: response.refreshToken ?? login.refreshToken,
        access: { ...login.access, [resource]: access },
      });
      memory.set(resource, access);

      return access.token;
    });
  };

  return {
    accessToken: (resource) => {
      const cached = memory.get(resource);
      if (usable(cached)) return Promise.resolve(cached.token);
      const pending = inFlight.get(resource);
      if (pending) return pending;
      const next = refreshed(resource).finally(() => inFlight.delete(resource));
      inFlight.set(resource, next);

      return next;
    },
    forget: (resource) => {
      memory.delete(resource);
    },
  };
};

export interface FileLockOptions {
  /** A lock older than this, or whose process is gone, is taken over (default 30 s). */
  staleMs?: number;
  /** How long to wait for the lock (default 30 s). */
  timeoutMs?: number;
}

/**
 * Runs `fn` holding `lockPath`, created exclusively (`O_CREAT|O_EXCL`, mode
 * 0600) with this process's pid and removed after. A lock left by a dead
 * process, or older than `staleMs`, is taken over.
 *
 * Node has no `flock`: this lock excludes other Node processes using it,
 * not the Rust CLI or the Python and Go SDKs (which `flock` `<config>.lock`).
 * Between them the token endpoint's 30 s refresh-token reuse window and the
 * session's retry cover a race.
 */
export const withFileLock = async <T>(
  lockPath: string,
  fn: () => Promise<T>,
  options: FileLockOptions = {},
): Promise<T> => {
  const staleMs = options.staleMs ?? 30_000;
  const deadline = Date.now() + (options.timeoutMs ?? 30_000);

  for (;;) {
    try {
      const handle = await open(lockPath, "wx", 0o600);
      try {
        await handle.writeFile(`${process.pid}\n`);
      } finally {
        await handle.close();
      }
      break;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
    }
    try {
      const [raw, info] = await Promise.all([
        readFile(lockPath, "utf8"),
        stat(lockPath),
      ]);
      const pid = Number.parseInt(raw.trim(), 10);
      let alive = Number.isInteger(pid) && pid > 0;
      if (alive) {
        try {
          process.kill(pid, 0);
        } catch (error) {
          alive = (error as NodeJS.ErrnoException).code === "EPERM";
        }
      }
      if (!alive || Date.now() - info.mtimeMs > staleMs) {
        await unlink(lockPath).catch(() => undefined);
        continue;
      }
    } catch {
      // Released or mid-write: try again.
    }
    if (Date.now() >= deadline) {
      throw new Error(`timed out waiting for the lock ${lockPath}`);
    }
    await new Promise((resolve) =>
      setTimeout(resolve, 25 + Math.random() * 50),
    );
  }

  try {
    return await fn();
  } finally {
    await unlink(lockPath).catch(() => undefined);
  }
};
