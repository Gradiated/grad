import type { ChildProcess } from "node:child_process";
import { TemporaryLoginError } from "./polling.js";
import { GradUsageError } from "./errors.js";
import { libraryPaths, searchPath } from "./cli-lookup.js";
import { lookupProgram } from "./lookup-program.js";

const LOGIN_PHASE_MS = 65_000;
const MAX_GRANT_SECONDS = 300;
const RENEWAL_COOLDOWN_MS = 5_000;
const MIN_REUSE_MS = 5_000;

const unref = (child: ChildProcess) => {
  child.unref();
  for (const pipe of child.stdio) {
    if (pipe && "unref" in pipe && typeof pipe.unref === "function") pipe.unref();
  }
};

const stopChild = (child: ChildProcess) => {
  child.kill("SIGKILL");
  child.stdout?.destroy();
  child.stderr?.destroy();
};

const loginError = () => new GradUsageError("Grad login unavailable. Retry the request. If it keeps failing, check grad --version, upgrade the Grad CLI on PATH if needed and run grad login.", "login_unavailable");

const temporaryStartupFailure = (error: unknown) => {
  if (!error || typeof error !== "object") return false;

  const { code, killed, signal } = error as { code?: unknown; killed?: boolean; signal?: string | null };
  if (killed || (signal && ["SIGKILL", "SIGTERM", "SIGINT", "SIGHUP"].includes(signal))) return true;

  return typeof code === "string" &&
    ["EAGAIN", "EINTR", "EMFILE", "ENFILE", "ENOMEM", "ETIMEDOUT", "EIO", "EBUSY"].includes(code);
};

// Background exchanges can finish with no waiter. Fulfill with the error
// so only an active waiter throws it.
type ExchangeResult = string | TemporaryLoginError | undefined;

/** Only the CLI can rotate a login. Concurrent requests share one exchange. */
export class CliLogin {
  #grant: { token: string; expiresAt: number; renewAt: number } | undefined;
  #pending: Promise<ExchangeResult> | undefined;
  readonly #rejected = new Map<string, number>();
  #timer: NodeJS.Timeout | undefined;
  readonly #waiters = new Set<symbol>();

  readonly #args: string[];
  readonly #session: string;

  constructor(baseURL: string, profile: string, session: string) {
    this.#args = ["__sdk-credential", "--profile=" + profile, "--base-url=" + baseURL, "--confirm"];
    this.#session = session;
  }

  private pruneRejections(now: number): void {
    for (const [grant, until] of this.#rejected) {
      if (until <= now) this.#rejected.delete(grant);
    }
  }

  reject(token: string): void {
    if (this.#grant?.token === token) this.#grant = undefined;
    // A delayed 401 must not undo the rejection of a newer grant.
    const now = performance.now();
    this.pruneRejections(now);
    this.#rejected.set(token, now + MAX_GRANT_SECONDS * 1000);
  }

  async token(rejected?: string, signal?: AbortSignal): Promise<string> {
    if (rejected) this.reject(rejected);
    const grant = this.#grant;
    if (grant && performance.now() < grant.renewAt) return grant.token;

    this.#pending ??= this.exchange().finally(() => {
      // Only a failed renewal that retained the old grant can delay another attempt.
      if (grant && this.#grant === grant) {
        grant.renewAt = Math.min(performance.now() + RENEWAL_COOLDOWN_MS, grant.expiresAt - MIN_REUSE_MS);
      }
      clearTimeout(this.#timer);
      this.#timer = undefined;
      this.#pending = undefined;
    });
    // Let the shared exchange finish without spending the request's deadline.
    if (this.#grant && performance.now() + MIN_REUSE_MS < this.#grant.expiresAt) return this.#grant.token;

    // Only the phase timer keeps Node alive, and only while a request needs it.
    const waiter = Symbol();
    const release = () => {
      if (this.#waiters.delete(waiter) && !this.#waiters.size) this.#timer?.unref();
    };
    if (!signal?.aborted) {
      this.#waiters.add(waiter);
      this.#timer?.ref();
      signal?.addEventListener("abort", release, { once: true });
    }
    try {
      let fresh = await this.#pending;
      // A concurrent 401 can replace the grant before this waiter resumes.
      // Join at most one existing exchange, without launching another.
      if (typeof fresh === "string" && this.#rejected.has(fresh) && !signal?.aborted) {
        fresh = await this.#pending;
      }

      if (fresh instanceof TemporaryLoginError) throw fresh;
      if (fresh && this.#grant?.token === fresh && performance.now() < this.#grant.expiresAt) return fresh;
      throw loginError();
    } finally {
      signal?.removeEventListener("abort", release);
      release();
    }
  }

  private armTimer(stop: () => void, delay = LOGIN_PHASE_MS): void {
    clearTimeout(this.#timer);
    this.#timer = setTimeout(stop, delay);
    if (!this.#waiters.size) this.#timer.unref();
  }

  private async discoverCli(cwd: string, libraries: NodeJS.ProcessEnv): Promise<string> {
    const { execFile } = await import("node:child_process");
    const env = process.platform === "win32"
      ? { PATH: searchPath(process.env), SystemRoot: process.env.SystemRoot, USERPROFILE: process.env.USERPROFILE }
      : { PATH: process.env.PATH ?? "", HOME: process.env.HOME, ...libraries };

    return new Promise((resolve, reject) => {
      const child = execFile(process.execPath, ["--input-type=module", "-", process.platform], { cwd, env, windowsHide: true }, (error, path) => {
        if (performance.now() >= deadline || temporaryStartupFailure(error)) reject(new TemporaryLoginError());
        else if (error || !path) reject(loginError());
        else resolve(path);
      });
      const deadline = performance.now() + LOGIN_PHASE_MS;
      const stop = () => {
        stopChild(child);
        reject(new TemporaryLoginError());
      };
      this.armTimer(stop);
      unref(child);
      child.stdin?.on("error", stop);
      child.stdin?.end(lookupProgram);
    });
  }

  private async exchange(): Promise<ExchangeResult> {
    let confirmedAt: number | undefined;
    try {
      const { execFile } = await import("node:child_process");
      // Pin the working directory across validation, discovery and CLI startup.
      const cwd = process.cwd();
      const env = { ...process.env };
      const libraries = await new Promise<NodeJS.ProcessEnv>((resolve, reject) => {
        this.armTimer(() => reject(new TemporaryLoginError()));
        void libraryPaths(cwd, env).then(resolve, reject);
      });
      const cli = await this.discoverCli(cwd, libraries);
      // The helper must use the same verified paths as the resolver.
      for (const key of Object.keys(env)) {
        const loaderSetting = process.platform !== "win32" && /^(LD_|DYLD_)/.test(key);
        if (loaderSetting || ["GRADIATED_API_KEY", "GRAD_API_KEY", "GRAD_SDK_SESSION", "GRAD_SDK_PENDING_SESSION"].includes(key.toUpperCase())) {
          delete env[key];
        }
      }
      Object.assign(env, libraries);
      env.GRAD_SDK_PENDING_SESSION = this.#session;

      const output = await new Promise<string | undefined>((resolve, reject) => {
        let readFailed = false;
        let probing = true;
        const child = execFile(cli, this.#args, { cwd, env, windowsHide: true, maxBuffer: 65537 }, (error, stdout) => {
          probing = false;
          // CLI startup can fail before the readiness byte. Never accept partial grant output.
          const unavailable = error?.code === 6 && !readFailed &&
            (stdout === "+" || (confirmedAt === undefined && stdout === ""));

          // EX_IOERR means the CLI validated the grant but could not deliver it.
          if ((confirmedAt === undefined && temporaryStartupFailure(error)) || error?.code === 74 || unavailable) resolve(undefined);
          else if (error) reject(loginError()); // Explicit refusal or invalid output.
          else if (readFailed || confirmedAt === undefined) resolve(undefined);
          else resolve(stdout.slice(1));
        });

        const stop = () => {
          probing = false;
          // A local timer expiring says nothing about the saved session.
          resolve(undefined);
          stopChild(child);
        };

        const startupDeadline = performance.now() + LOGIN_PHASE_MS;
        this.armTimer(stop);
        unref(child);
        // Allow a usage error to arrive after EPIPE, but don't wait a full
        // phase for a launcher whose descendants inherited its output pipes.
        child.stdin?.on("error", () => {
          if (!probing) return;

          probing = false;
          this.armTimer(stop, Math.min(1_000, startupDeadline - performance.now()));
        });
        // Let the helper finish persisting any rotation even if our pipe fails.
        child.stdout?.on("error", () => { readFailed = true; });
        child.stdout?.once("data", (chunk: string | Buffer) => {
          if (!probing) return;

          probing = false;
          // A busy event loop can dispatch stdout before an overdue timer.
          if (child.killed || performance.now() >= startupDeadline) return stop();
          if (chunk.toString() !== "+") {
            reject(loginError());
            return stopChild(child);
          }

          // The CLI's 60-second timer is running. Give it a fresh window
          // to finish and persist rotation before confirming this launch.
          this.armTimer(stop);
          confirmedAt = performance.now();
          child.stdin?.end("!");
        });
        child.stdin?.write("?");
      });
      if (output === undefined) return new TemporaryLoginError(); // Keep any still-usable grant.
      const { access_token: token, expires_in: ttl } = JSON.parse(output);
      if (confirmedAt !== undefined && typeof token === "string" && /^grada_\S+$/.test(token) && Number.isInteger(ttl) && ttl > 0 && ttl <= MAX_GRANT_SECONDS) {
        const now = performance.now();
        this.pruneRejections(now);
        const expiresAt = confirmedAt + ttl * 1000;
        if (this.#rejected.has(token) || expiresAt <= now) return undefined;
        this.#grant = { token, expiresAt, renewAt: expiresAt - 30_000 };
        return token;
      }
    } catch (error) {
      if (error instanceof TemporaryLoginError) return error;
      // Before confirmation the helper has not checked the saved session.
      if (confirmedAt === undefined) return temporaryStartupFailure(error) ? new TemporaryLoginError() : undefined;
      // Subprocess diagnostics may contain credentials.
    }
    // Background renewals may have no waiter. Record refusal without an unhandled rejection.
    this.#grant = undefined;
    return undefined;
  }
}
