import { GradUsageError } from "./errors.js";

const LOGIN_PHASE_MS = 65_000;
const MAX_GRANT_SECONDS = 300;

// Never let Windows search the working directory for a bare executable.
export const windowsCli = async (env: NodeJS.ProcessEnv): Promise<string> => {
  const { realpathSync, statSync } = await import("node:fs");
  const { dirname, isAbsolute, join, parse, relative, resolve, sep } = await import("node:path");
  const cwd = process.cwd();
  const identity = statSync(cwd, { bigint: true });

  // Separate shares can expose the same directory under unrelated names.
  const outsideCheckout = (dir: string, canonical: boolean): boolean => {
    let ancestor = dir;
    for (;;) {
      try {
        const current = statSync(ancestor, { bigint: true });
        if (current.dev === identity.dev && current.ino === identity.ino) return false;
      } catch (error) {
        // Restricted processes may read an installation but not its parents.
        // Only disjoint canonical paths on the same root can settle that case.
        if (!canonical || ancestor === dir) return false;
        const code = (error as NodeJS.ErrnoException).code;
        if (code !== "ERR_ACCESS_DENIED" && code !== "EACCES" && code !== "EPERM") return false;
        const root = realpathSync.native(cwd);
        if (parse(root).root !== parse(dir).root) return false;
        const suffix = relative(root, dir);
        return suffix === ".." || suffix.startsWith(".." + sep);
      }
      const parent = dirname(ancestor);
      if (parent === ancestor) return true;
      ancestor = parent;
    }
  };

  // Node worker threads can inherit a case-sensitive copy of the Windows environment.
  const path = env.PATH ?? Object.entries(env).find(([key]) => key.toLowerCase() === "path")?.[1] ?? "";

  for (const entry of path.split(";")) {
    const directory = entry.replace(/^"|"$/g, "");
    if (!isAbsolute(directory) || (process.platform === "win32" && parse(directory).root.length <= 1)) continue;
    try {
      const original = resolve(directory);
      const dir = realpathSync.native(original);
      const target = realpathSync.native(join(dir, "grad.exe"));
      if (!/\.exe$/i.test(target)) continue;
      // Check both sides of directory junctions and executable links.
      if (original !== dir && !outsideCheckout(original, false)) continue;
      if (!outsideCheckout(dir, true)) continue;
      const targetDir = dirname(target);
      if (targetDir !== dir && !outsideCheckout(targetDir, true)) continue;
      // Launch the checked path even if the PATH entry or link is redirected later.
      if (statSync(target).isFile()) return target;
    } catch {
      // Ignore missing PATH entries.
    }
  }
  throw new Error("Grad CLI unavailable");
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

  reject(token: string): void {
    if (this.#grant?.token === token) this.#grant = undefined;
    // A delayed 401 must not undo the rejection of a newer grant.
    this.#rejected.set(token, performance.now() + MAX_GRANT_SECONDS * 1000);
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

  private async exchange(): Promise<string | undefined> {
    let launched = false;
    try {
      const { execFile } = await import("node:child_process");
      const cli = process.platform === "win32" ? await windowsCli(process.env) : "grad";
      const env = { ...process.env };
      for (const key of Object.keys(env)) {
        if (["GRADIATED_API_KEY", "GRAD_API_KEY", "GRAD_SDK_SESSION", "GRAD_SDK_PENDING_SESSION"].includes(key.toUpperCase())) {
          delete env[key];
        }
      }
      env.GRAD_SDK_PENDING_SESSION = this.#session;

      let confirmedAt: number | undefined;
      const output = await new Promise<string | undefined>((resolve, reject) => {
        const child = execFile(cli, this.#args, { env, windowsHide: true, maxBuffer: 65537 }, (error, stdout) => {
          if (confirmedAt !== undefined && error?.code === 6 && stdout === "+") resolve(undefined);
          else if (error || confirmedAt === undefined) reject(new Error("Grad login failed"));
          else resolve(stdout.slice(1));
        });

        launched = child.pid !== undefined;
        const stop = () => {
          child.kill("SIGKILL");
          child.stdout?.destroy();
          child.stderr?.destroy();
          reject(new Error("Grad login unavailable"));
        };

        const startupDeadline = performance.now() + LOGIN_PHASE_MS;
        const timer = setTimeout(stop, LOGIN_PHASE_MS);
        this.#timer = timer;
        if (!this.#waiters.size) timer.unref();
        child.unref();
        for (const pipe of child.stdio) {
          if (pipe && "unref" in pipe && typeof pipe.unref === "function") pipe.unref();
        }
        child.stdin?.on("error", () => {
          if (confirmedAt === undefined) stop();
        });
        child.stdout?.once("data", (chunk: string | Buffer) => {
          // A busy event loop can dispatch stdout before an overdue timer.
          if (child.killed || performance.now() >= startupDeadline || chunk.toString() !== "+") return stop();

          // The CLI's 60-second timer is running. Give it a fresh window
          // to finish and persist rotation before confirming this launch.
          timer.refresh();
          confirmedAt = performance.now();
          child.stdin?.end("!");
        });
        child.stdin?.write("?");
      });
      if (output === undefined) return undefined; // Keep any still-usable grant.
      const { access_token: token, expires_in: ttl } = JSON.parse(output);
      if (confirmedAt !== undefined && typeof token === "string" && /^grada_\S+$/.test(token) && Number.isInteger(ttl) && ttl > 0 && ttl <= MAX_GRANT_SECONDS) {
        const now = performance.now();
        for (const [grant, until] of this.#rejected) {
          if (until <= now) this.#rejected.delete(grant);
        }
        if (this.#rejected.has(token)) return undefined;
        this.#grant = { token, expiresAt: confirmedAt + ttl * 1000 };
        return token;
      }
    } catch {
      // A lookup or spawn failure says nothing about the saved session.
      if (!launched) return undefined;
      // Subprocess diagnostics may contain credentials.
    }
    // Background renewals may have no waiter. Record refusal without an unhandled rejection.
    this.#grant = undefined;
    return undefined;
  }
}
