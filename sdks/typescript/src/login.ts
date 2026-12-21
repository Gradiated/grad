import { GradUsageError } from "./errors.js";

// Never let Windows search the working directory for a bare executable.
export const windowsCli = async (env: NodeJS.ProcessEnv): Promise<string> => {
  const { realpathSync, statSync } = await import("node:fs");
  const { isAbsolute, join, parse } = await import("node:path");
  const cwd = realpathSync.native(process.cwd()).toLowerCase();
  // Node worker threads can inherit a case-sensitive copy of the Windows environment.
  const path = env.PATH ?? Object.entries(env).find(([key]) => key.toLowerCase() === "path")?.[1] ?? "";

  for (const entry of path.split(";")) {
    const directory = entry.replace(/^"|"$/g, "");
    if (!isAbsolute(directory) || (process.platform === "win32" && parse(directory).root.length <= 1)) continue;
    try {
      if (realpathSync.native(directory).toLowerCase() === cwd) continue;
      const candidate = join(directory, "grad.exe");
      if (statSync(candidate).isFile()) return candidate;
    } catch {
      // Ignore missing PATH entries.
    }
  }
  throw new Error("Grad CLI unavailable");
};

/** Only the CLI can rotate a login. Concurrent requests share one exchange. */
export class CliLogin {
  #grant?: { token: string; renewAt: number };
  #pending: Promise<string> | undefined;

  readonly #args: string[];
  readonly #session: string;

  constructor(baseURL: string, profile: string, session: string) {
    this.#args = ["__sdk-credential", "--profile=" + profile, "--base-url=" + baseURL];
    this.#session = session;
  }

  async token(rejected?: string): Promise<string> {
    if (this.#grant && this.#grant.token !== rejected && performance.now() < this.#grant.renewAt) {
      return this.#grant.token;
    }
    return this.#pending ??= this.exchange().finally(() => { this.#pending = undefined; });
  }

  private async exchange(): Promise<string> {
    if (this.#grant) this.#grant.renewAt = 0;
    const start = performance.now();
    try {
      const { execFile } = await import("node:child_process");
      const cli = process.platform === "win32" ? await windowsCli(process.env) : "grad";
      const output = await new Promise<string>((resolve, reject) => {
        execFile(cli, this.#args, {
          env: { ...process.env, GRAD_SDK_SESSION: this.#session }, windowsHide: true,
          // The helper shields rotation from SIGTERM. Enforce the outer limit
          // only after its own 60-second exchange budget has elapsed.
          timeout: 65_000, killSignal: "SIGKILL",
        }, (error, stdout) => error ? reject(error) : resolve(stdout));
      });
      const { access_token: token, expires_in: ttl } = JSON.parse(output);
      if (typeof token === "string" && /^grada_\S+$/.test(token) && Number.isInteger(ttl) && ttl > 0 && ttl <= 300) {
        this.#grant = { token, renewAt: start + (ttl - 30) * 1000 };
        return token;
      }
    } catch {
      // Subprocess diagnostics may contain credentials.
    }
    throw new GradUsageError("Grad login unavailable. Retry the request. If it keeps failing, check that grad is on PATH and run grad login.", "login_unavailable");
  }
}
