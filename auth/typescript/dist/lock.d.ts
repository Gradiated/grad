/** A lock (or `.break`) older than this is stale: past any token request. */
export declare const LOCK_STALE_MS = 60000;
/** How long acquiring waits: past the stale age. */
export declare const LOCK_TIMEOUT_MS = 90000;
export interface LockOptions {
    /** A lock older than this is taken over (default 60 s). */
    staleMs?: number;
    /** How long to wait for the lock (default 90 s). */
    timeoutMs?: number;
    /** @internal Tests only: runs in a takeover after the re-check, before the move (a paused taker). */
    beforeTakeoverMove?: () => Promise<void>;
}
/** The lock directory of a config file: `<config>.lock.d`, the same in every Gradiated client. */
export declare const configLockDir: (configPath: string) => string;
/** This process's host field: the host name, and on Linux its PID namespace. */
export declare const lockHost: () => string;
/**
 * Runs `fn` holding the lock directory `lockDir` (spec/fixtures/auth/README.md,
 * "The config lock"). Throws when the lock isn't free within `timeoutMs`.
 */
export declare const withLockDir: <T>(lockDir: string, fn: () => Promise<T>, options?: LockOptions) => Promise<T>;
