import { GradUsageError } from "./errors.js";

const LOGIN_PHASE_MS = 65_000;

// Never let Windows search the working directory for a bare executable.
export const windowsCli = async (env: NodeJS.ProcessEnv): Promise<string> => {
  const { realpathSync, statSync } = await import("node:fs");
  const { dirname, isAbsolute, join, parse, relative, resolve, sep } = await import("node:path");
  const cwd = process.cwd();
  const roots = new Set([cwd, realpathSync.native(cwd)]);
  const identity = statSync(cwd, { bigint: true });

  const inWorkingDirectory = (dir: string): boolean => {
    for (const root of roots) {
      const suffix = relative(root, dir);
      if (isAbsolute(suffix) || suffix === ".." || suffix.startsWith(".." + sep)) continue;

      // Windows allows case-sensitive siblings. Only stat the possible checkout root.
      let ancestor = dir;
      if (suffix) {
        for (const _ of suffix.split(sep)) ancestor = dirname(ancestor);
      }
      const current = statSync(ancestor, { bigint: true });
      if (current.dev === identity.dev && current.ino === identity.ino) return true;
    }
    return false;
  };

  // Node worker threads can inherit a case-sensitive copy of the Windows environment.
  const path = env.PATH ?? Object.entries(env).find(([key]) => key.toLowerCase() === "path")?.[1] ?? "";

  for (const entry of path.split(";")) {
    const directory = entry.replace(/^"|"$/g, "");
    if (!isAbsolute(directory) || (process.platform === "win32" && parse(directory).root.length <= 1)) continue;
    try {
      // A junction inside the checkout can redirect to an otherwise external helper.
      const original = resolve(directory);
      if (inWorkingDirectory(original)) continue;
      const dir = realpathSync.native(original);
      if (dir !== original && inWorkingDirectory(dir)) continue;
      const target = realpathSync.native(join(dir, "grad.exe"));
      if (!/\.exe$/i.test(target)) continue;
      const targetDir = dirname(target);
      if (targetDir !== dir && inWorkingDirectory(targetDir)) continue;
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

  readonly #args: string[];
  readonly #session: string;

  constructor(baseURL: string, profile: string, session: string) {
    this.#args = ["__sdk-credential", "--profile=" + profile, "--base-url=" + baseURL, "--confirm"];
    this.#session = session;
  }

  reject(token: string): void {
    if (this.#grant?.token === token) this.#grant = undefined;
  }

  async token(rejected?: string): Promise<string> {
    if (rejected) this.reject(rejected);
    if (this.#grant && performance.now() + 30_000 < this.#grant.expiresAt) return this.#grant.token;

    const fresh = await (this.#pending ??= this.exchange().finally(() => { this.#pending = undefined; }));
    if (fresh) return fresh;
    // A concurrent 401 may have invalidated the grant while the CLI was running.
    if (this.#grant && performance.now() + 5_000 < this.#grant.expiresAt) return this.#grant.token;
    throw loginError();
  }

  private async exchange(): Promise<string | undefined> {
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
          clearTimeout(timer);
          if (confirmedAt !== undefined && error?.code === 6 && stdout === "+") resolve(undefined);
          else if (error || confirmedAt === undefined) reject(new Error("Grad login failed"));
          else resolve(stdout.slice(1));
        });

        const stop = () => {
          clearTimeout(timer);
          child.kill("SIGKILL");
          child.stdout?.destroy();
          child.stderr?.destroy();
          reject(new Error("Grad login unavailable"));
        };

        const startupDeadline = performance.now() + LOGIN_PHASE_MS;
        const timer = setTimeout(stop, LOGIN_PHASE_MS);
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
      if (output === undefined) return undefined; // Session rechecked by the CLI.
      const { access_token: token, expires_in: ttl } = JSON.parse(output);
      if (confirmedAt !== undefined && typeof token === "string" && /^grada_\S+$/.test(token) && Number.isInteger(ttl) && ttl > 0 && ttl <= 300) {
        this.#grant = { token, expiresAt: confirmedAt + ttl * 1000 };
        return token;
      }
    } catch {
      // Subprocess diagnostics may contain credentials.
    }
    this.#grant = undefined;
    throw loginError();
  }
}
