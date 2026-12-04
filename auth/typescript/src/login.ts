import { randomBytes } from "node:crypto";
import { hostname } from "node:os";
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
  /** A rotated login the store failed to save: used (and saved again) until it is saved. */
  let unsaved: StoredLogin | null = null;
  const load = async () => unsaved ?? (await options.store.load());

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
    const outside = await load();
    if (!outside) throw required();
    const stored = outside.access[resource];
    if (usable(stored)) {
      memory.set(resource, stored);
      return stored.token;
    }

    return options.store.lock(async () => {
      let login = await load();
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
        const again = await load();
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
      const next = quiet({
        refreshToken: response.refreshToken ?? login.refreshToken,
        access: { ...login.access, [resource]: access },
      });
      try {
        await options.store.save(next);
        unsaved = null;
      } catch {
        // The refresh token is spent: keep its rotation in memory and save
        // it again with the next refresh, rather than lose the login.
        unsaved = next;
      }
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
  /** A lock older than this is taken over (default 60 s, past any token request). */
  staleMs?: number;
  /** How long to wait for the lock (default 90 s, past the stale age). */
  timeoutMs?: number;
}

/** The lock directory of a config file: `<config>.lock.d`, the same in every Gradiated client. */
export const configLockDir = (configPath: string): string =>
  `${configPath}.lock.d`;

/** A takeover marker older than this was left by a crashed taker. */
const BREAK_STALE_MS = 10_000;

interface Owner {
  nonce: string;
  pid: number;
  host: string;
}

const readOwner = async (lockDir: string): Promise<Owner | null> => {
  const text = await readFile(`${lockDir}/owner`, "utf8").catch(() => null);
  const [nonce, pid, host] = (text ?? "").split("\n");
  return nonce && pid && host !== undefined
    ? { nonce, pid: Number(pid), host }
    : null;
};

/** Whether a process of this host with `pid` is gone (EPERM: it exists, not ours). */
const processGone = (pid: number): boolean => {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return false;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === "ESRCH";
  }
};

/**
 * Runs `fn` holding the lock directory `lockDir`: the cross-process lock
 * every Gradiated client takes around a refresh (the CLI, and the
 * TypeScript, Python, Go and Rust libraries), portable and the same
 * everywhere (spec/fixtures/auth/README.md):
 *
 * - acquire: `mkdir` (atomic, mode 0700), write `owner` (nonce, pid, host)
 *   and read it back; a missing or foreign owner means another waiter took
 *   the lock over meanwhile: try again;
 * - stale: an owner of this host whose process is gone, or a lock older
 *   than `staleMs` (by the directory's mtime);
 * - take over a stale lock only while holding `<lockDir>.break` (a second
 *   `mkdir`), re-checking under it that the same owner still holds it, by
 *   renaming it aside and removing it; a `.break` older than 10 s is left
 *   from a crashed taker and removed;
 * - every wait checks the deadline and sleeps 25-75 ms;
 * - release: remove `owner` and the directory, only while `owner` still
 *   holds this holder's nonce.
 */
export const withLockDir = async <T>(
  lockDir: string,
  fn: () => Promise<T>,
  options: LockOptions = {},
): Promise<T> => {
  const staleMs = options.staleMs ?? 60_000;
  const deadline = Date.now() + (options.timeoutMs ?? 90_000);
  const nonce = randomBytes(16).toString("hex");
  const host = hostname();
  const breakDir = `${lockDir}.break`;

  const stale = async (): Promise<Owner | "unowned" | null> => {
    const info = await stat(lockDir).catch(() => null);
    if (!info) return null;
    const owner = await readOwner(lockDir);
    if (owner && owner.host === host && processGone(owner.pid)) return owner;
    if (Date.now() - info.mtimeMs < staleMs) return null;
    return owner ?? "unowned";
  };

  const takeOver = async (seen: Owner | "unowned"): Promise<void> => {
    try {
      await mkdir(breakDir, { mode: 0o700 });
    } catch {
      const info = await stat(breakDir).catch(() => null);
      if (info && Date.now() - info.mtimeMs >= BREAK_STALE_MS) {
        await rmdir(breakDir).catch(() => undefined);
      }
      return;
    }
    try {
      // Still the lock we judged stale? A new holder may have replaced it.
      const owner = await readOwner(lockDir);
      const same =
        seen === "unowned" ? owner === null : owner?.nonce === seen.nonce;
      if (same && (await stale()) !== null) {
        const aside = `${lockDir}.stale-${nonce}`;
        await rename(lockDir, aside);
        await rm(aside, { recursive: true, force: true });
      }
    } catch {
      // Gone already, or not ours to move: wait again.
    } finally {
      await rmdir(breakDir).catch(() => undefined);
    }
  };

  for (;;) {
    let created = false;
    try {
      await mkdir(lockDir, { mode: 0o700 });
      created = true;
      await writeFile(
        `${lockDir}/owner`,
        `${nonce}\n${process.pid}\n${host}\n${Date.now()}\n`,
        { mode: 0o600 },
      );
      if ((await readOwner(lockDir))?.nonce === nonce) break;
    } catch (error) {
      if (!created && (error as NodeJS.ErrnoException).code !== "EEXIST") {
        throw error;
      }
      if (created) {
        // Our directory was moved away mid-write, or the write failed.
        const owner = await readOwner(lockDir);
        if (!owner) await rmdir(lockDir).catch(() => undefined);
      }
    }
    if (!created) {
      const seen = await stale();
      if (seen !== null) await takeOver(seen);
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
    if ((await readOwner(lockDir))?.nonce === nonce) {
      await unlink(`${lockDir}/owner`).catch(() => undefined);
      await rmdir(lockDir).catch(() => undefined);
    }
  }
};
