/**
 * The config lock every Gradiated client takes around a refresh: the CLI and
 * the TypeScript, Python, Go and Rust SDKs. A lock directory, portable and
 * the same everywhere; the protocol is in spec/fixtures/auth/README.md ("The
 * config lock"), and this file follows it step by step.
 */
import { randomBytes } from "node:crypto";
import {
  mkdir,
  readFile,
  rename,
  rm,
  rmdir,
  stat,
  writeFile,
} from "node:fs/promises";
import { statSync } from "node:fs";
import { hostname } from "node:os";
import { dirname } from "node:path";

/** A lock (or `.break`) older than this is stale: past any token request. */
export const LOCK_STALE_MS = 60_000;
/** How long acquiring waits: past the stale age. */
export const LOCK_TIMEOUT_MS = 90_000;

export interface LockOptions {
  /** A lock older than this is taken over (default 60 s). */
  staleMs?: number;
  /** How long to wait for the lock (default 90 s). */
  timeoutMs?: number;
  /** @internal Tests only: runs in a takeover after the re-check, before the move (a paused taker). */
  beforeTakeoverMove?: () => Promise<void>;
}

/** The lock directory of a config file: `<config>.lock.d`, the same in every Gradiated client. */
export const configLockDir = (configPath: string): string =>
  `${configPath}.lock.d`;

interface Owner {
  nonce: string;
  pid: number;
  host: string;
}

/** This process's host field: the host name, and on Linux its PID namespace. */
export const lockHost = (): string => {
  if (process.platform !== "linux") return hostname();
  let ns = "?";
  try {
    ns = String(statSync("/proc/self/ns/pid").ino);
  } catch {
    // No /proc: pids are never trusted (age only).
  }
  return `${hostname()}#pidns=${ns}`;
};

const readOwner = async (dir: string): Promise<Owner | null> => {
  const text = await readFile(`${dir}/owner`, "utf8").catch(() => null);
  const [nonce, pid, host] = (text ?? "").split("\n");
  return nonce && pid && /^\d+$/.test(pid) && host !== undefined
    ? { nonce, pid: Number(pid), host }
    : null;
};

/** Whether `pid` is gone (EPERM: it exists, not ours). */
const processGone = (pid: number): boolean => {
  if (!Number.isSafeInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return false;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === "ESRCH";
  }
};

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const hex = (bytes: number) => randomBytes(bytes).toString("hex");

/** A directory created with an owner file of ours: "held", "lost" (someone else's) or "exists". */
const create = async (
  dir: string,
  owner: string,
  nonce: string,
): Promise<"held" | "lost" | "exists"> => {
  try {
    await mkdir(dir, { mode: 0o700 });
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === "EEXIST") return "exists";
    if (code === "ENOENT") {
      await mkdir(dirname(dir), { recursive: true });
      return "lost";
    }
    throw error;
  }
  try {
    // Exclusive: a writer whose directory was replaced never overwrites
    // the new holder's owner.
    await writeFile(`${dir}/owner`, owner, { mode: 0o600, flag: "wx" });
  } catch {
    // Lost to another writer, or the directory moved away.
  }
  const read = await readOwner(dir);
  if (read?.nonce === nonce) return "held";
  // Moved away under us: an empty directory at the path is never a holder's.
  if (!read) await rmdir(dir).catch(() => undefined);
  return "lost";
};

/**
 * Removes `dir` only if its owner is still `expected` (a nonce, or null for
 * none): moves it aside, checks, and puts back a directory that turned out
 * to be someone else's.
 */
const removeIfSame = async (
  dir: string,
  expected: string | null,
): Promise<void> => {
  const aside = `${dir}.gone-${hex(8)}`;
  try {
    await rename(dir, aside);
  } catch {
    return;
  }
  const owner = await readOwner(aside);
  if ((owner?.nonce ?? null) !== expected) {
    const taken = await stat(dir).catch(() => null);
    if (
      !taken &&
      (await rename(aside, dir).then(
        () => true,
        () => false,
      ))
    ) {
      return;
    }
  }
  await rm(aside, { recursive: true, force: true }).catch(() => undefined);
};

/**
 * Runs `fn` holding the lock directory `lockDir` (spec/fixtures/auth/README.md,
 * "The config lock"). Throws when the lock isn't free within `timeoutMs`.
 */
export const withLockDir = async <T>(
  lockDir: string,
  fn: () => Promise<T>,
  options: LockOptions = {},
): Promise<T> => {
  const staleMs = options.staleMs ?? LOCK_STALE_MS;
  const deadline = Date.now() + (options.timeoutMs ?? LOCK_TIMEOUT_MS);
  const nonce = hex(16);
  const host = lockHost();
  const pidsTrusted = !host.endsWith("#pidns=?");
  const ownerText = `${nonce}\n${process.pid}\n${host}\n${Date.now()}\n`;
  const breakDir = `${lockDir}.break`;

  /** The owner of a stale `dir` ("unowned" when none), or null when it is live or gone. */
  const stale = async (dir: string): Promise<Owner | "unowned" | null> => {
    const info = await stat(dir).catch(() => null);
    if (!info) return null;
    const owner = await readOwner(dir);
    if (owner && pidsTrusted && owner.host === host && processGone(owner.pid)) {
      return owner;
    }
    if (Date.now() - info.mtimeMs < staleMs) return null;
    return owner ?? "unowned";
  };
  const nonceOf = (seen: Owner | "unowned") =>
    seen === "unowned" ? null : seen.nonce;

  const takeOver = async (seen: Owner | "unowned"): Promise<void> => {
    const got = await create(breakDir, ownerText, nonce);
    if (got !== "held") {
      if (got === "exists") {
        const staleBreak = await stale(breakDir);
        if (staleBreak) await removeIfSame(breakDir, nonceOf(staleBreak));
      }
      return;
    }
    try {
      const again = await stale(lockDir);
      if (again && nonceOf(again) === nonceOf(seen)) {
        await options.beforeTakeoverMove?.();
        await removeIfSame(lockDir, nonceOf(seen));
      }
    } finally {
      await removeIfSame(breakDir, nonce);
    }
  };

  for (;;) {
    const got = await create(lockDir, ownerText, nonce);
    if (got === "held") break;
    if (got === "exists") {
      const seen = await stale(lockDir);
      if (seen) await takeOver(seen);
    }
    if (Date.now() >= deadline) {
      throw new Error(`timed out waiting for the lock ${lockDir}`);
    }
    await sleep(25 + Math.random() * 50);
  }

  try {
    return await fn();
  } finally {
    await removeIfSame(lockDir, nonce);
  }
};
