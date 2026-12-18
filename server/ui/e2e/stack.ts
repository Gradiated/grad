// Playwright global setup: starts grad-test-stack (grad-server serving
// this package's dist/, Postgres, SeaweedFS, the fake inference server, the eval
// worker and the reference trainer worker) and tears it down afterwards.
// GRAD_E2E_BASE_URL + GRAD_E2E_API_KEY point the suite at a stack you started yourself.
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";

const repo = path.resolve(import.meta.dirname, "../../..");
const harness = path.resolve(
  repo,
  process.env.GRAD_TEST_STACK ?? path.join(process.env.CARGO_TARGET_DIR ?? "target", "debug", "grad-test-stack"),
);

export default async (): Promise<() => Promise<void>> => {
  if (process.env.GRAD_E2E_BASE_URL) return async () => undefined;
  if (!existsSync(path.join(repo, "server", "ui", "dist", "index.html"))) throw new Error("build the UI first: pnpm -C server/ui exec vite build");

  if (!existsSync(harness)) throw new Error(`Build the test stack first: ${harness} is missing`);
  const child = spawn(harness, ["--auth", "api_key", "--worker", "reference"], {
    cwd: repo,
    stdio: ["pipe", "pipe", "pipe"],
  });
  let stderr = "";
  child.stderr.on("data", (c: Buffer) => (stderr = (stderr + c.toString()).slice(-20_000)));
  const info = await new Promise<{ base_url: string; api_key: string }>((resolve, reject) => {
    let out = "";
    const timer = setTimeout(() => reject(new Error(`stack did not start:\n${stderr}`)), 240_000);
    child.stdout.on("data", (c: Buffer) => {
      out += c.toString();
      const nl = out.indexOf("\n");
      if (nl < 0) return;
      clearTimeout(timer);
      resolve(JSON.parse(out.slice(0, nl)) as { base_url: string; api_key: string });
    });
    child.once("exit", (code) => reject(new Error(`stack exited with ${code}:\n${stderr}`)));
  });
  process.env.GRAD_E2E_BASE_URL = info.base_url;
  process.env.GRAD_E2E_API_KEY = info.api_key;

  return async () => {
    if (child.exitCode !== null) return;
    const exited = new Promise((r) => child.once("exit", r));
    child.stdin.end(); // closing stdin tears the stack (and its containers) down
    const kill = setTimeout(() => child.kill("SIGKILL"), 45_000);
    await exited;
    clearTimeout(kill);
  };
};
