import { GradUsageError } from "./errors.js";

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
      const output = await new Promise<string>((resolve, reject) => {
        execFile("grad", this.#args, {
          env: { ...process.env, GRAD_SDK_SESSION: this.#session }, timeout: 65_000, windowsHide: true,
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
    throw new GradUsageError("Could not use your Grad login. Update the Grad CLI and run `grad login` again, or set GRADIATED_API_KEY.", "login_failed");
  }
}
