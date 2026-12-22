import type { ChildProcess } from "node:child_process";
import { GradUsageError } from "./errors.js";
import { searchPath } from "./cli-lookup.js";
import { lookupProgram } from "./lookup-program.js";

const LOGIN_PHASE_MS = 65_000;
const MAX_GRANT_SECONDS = 300;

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

const loginError = () => new GradUsageError("Grad login unavailable. Retry the request. If it keeps failing, check that grad is on PATH and run grad login.", "login_unavailable");

/** Only the CLI can rotate a login. Concurrent requests share one exchange. */
export class CliLogin {
  #grant: { token: string; expiresAt: number } | undefined;
  #pending: Promise<string | undefined> | undefined;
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
    if (this.#grant && performance.now() + 30_000 < this.#grant.expiresAt) return this.#grant.token;

    this.#pending ??= this.exchange().finally(() => {
      clearTimeout(this.#timer);
      this.#timer = undefined;
      this.#pending = undefined;
    });
    // Let the shared exchange finish without spending the request's deadline.
    if (this.#grant && performance.now() + 5_000 < this.#grant.expiresAt) return this.#grant.token;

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
      const fresh = await this.#pending;
      if (fresh && this.#grant?.token === fresh && performance.now() < this.#grant.expiresAt) return fresh;
      throw loginError();
    } finally {
      signal?.removeEventListener("abort", release);
      release();
    }
  }

  private armTimer(stop: () => void): void {
    clearTimeout(this.#timer);
    this.#timer = setTimeout(stop, LOGIN_PHASE_MS);
    if (!this.#waiters.size) this.#timer.unref();
  }

  private async discoverCli(): Promise<string> {
    const { execFile } = await import("node:child_process");
    // Node may need a library search path to start. Keep application options
    // and credentials out of the process that only locates the CLI.
    const env: NodeJS.ProcessEnv = { PATH: process.env.PATH ?? "" };
    if (process.platform === "win32") {
      env.PATH = searchPath(process.env);
      env.SystemRoot = process.env.SystemRoot;
    } else if (process.platform === "darwin") {
      env.DYLD_LIBRARY_PATH = process.env.DYLD_LIBRARY_PATH;
      env.DYLD_FALLBACK_LIBRARY_PATH = process.env.DYLD_FALLBACK_LIBRARY_PATH;
    } else {
      env.LD_LIBRARY_PATH = process.env.LD_LIBRARY_PATH;
    }

    return new Promise((resolve, reject) => {
      const child = execFile(process.execPath, ["--input-type=module", "-", process.platform], { env, windowsHide: true }, (error, path) => {
        if (error || !path || performance.now() >= deadline) reject(loginError());
        else resolve(path);
      });
      const deadline = performance.now() + LOGIN_PHASE_MS;
      const stop = () => {
        stopChild(child);
        reject(loginError());
      };
      this.armTimer(stop);
      unref(child);
      child.stdin?.on("error", stop);
      child.stdin?.end(lookupProgram);
    });
  }

  private async exchange(): Promise<string | undefined> {
    let confirmedAt: number | undefined;
    try {
      const { execFile } = await import("node:child_process");
      const cli = await this.discoverCli();
      const env = { ...process.env };
      for (const key of Object.keys(env)) {
        if (["GRADIATED_API_KEY", "GRAD_API_KEY", "GRAD_SDK_SESSION", "GRAD_SDK_PENDING_SESSION"].includes(key.toUpperCase())) {
          delete env[key];
        }
      }
      env.GRAD_SDK_PENDING_SESSION = this.#session;

      const output = await new Promise<string | undefined>((resolve, reject) => {
        const child = execFile(cli, this.#args, { env, windowsHide: true, maxBuffer: 65537 }, (error, stdout) => {
          if (confirmedAt !== undefined && error?.code === 6 && stdout === "+") resolve(undefined);
          else if (error || confirmedAt === undefined) reject(new Error("Grad login failed"));
          else resolve(stdout.slice(1));
        });

        const stop = () => {
          stopChild(child);
          reject(loginError());
        };

        const startupDeadline = performance.now() + LOGIN_PHASE_MS;
        this.armTimer(stop);
        unref(child);
        child.stdin?.on("error", () => {
          if (confirmedAt === undefined) stop();
        });
        child.stdout?.once("data", (chunk: string | Buffer) => {
          // A busy event loop can dispatch stdout before an overdue timer.
          if (child.killed || performance.now() >= startupDeadline || chunk.toString() !== "+") return stop();

          // The CLI's 60-second timer is running. Give it a fresh window
          // to finish and persist rotation before confirming this launch.
          this.armTimer(stop);
          confirmedAt = performance.now();
          child.stdin?.end("!");
        });
        child.stdin?.write("?");
      });
      if (output === undefined) return undefined; // Keep any still-usable grant.
      const { access_token: token, expires_in: ttl } = JSON.parse(output);
      if (confirmedAt !== undefined && typeof token === "string" && /^grada_\S+$/.test(token) && Number.isInteger(ttl) && ttl > 0 && ttl <= MAX_GRANT_SECONDS) {
        const now = performance.now();
        this.pruneRejections(now);
        if (this.#rejected.has(token) || confirmedAt + ttl * 1000 <= now) return undefined;
        this.#grant = { token, expiresAt: confirmedAt + ttl * 1000 };
        return token;
      }
    } catch {
      // Before confirmation the helper has not checked the saved session.
      if (confirmedAt === undefined) return undefined;
      // Subprocess diagnostics may contain credentials.
    }
    // Background renewals may have no waiter. Record refusal without an unhandled rejection.
    this.#grant = undefined;
    return undefined;
  }
}
