import { execFileSync, execSync } from "node:child_process";
import { PassThrough } from "node:stream";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { tmpdir } from "node:os";
import { join, resolve, win32 } from "node:path";
import { expect, it, vi } from "vitest";
import { Grad } from "../src/client.js";
import { canReconnect, pollUntil } from "../src/polling.js";
import { CliLogin } from "../src/login.js";
import { createLookup, libraryPaths, searchPath } from "../src/cli-lookup.js";
import { lookupProgram } from "../src/lookup-program.js";
import { Transport } from "../src/transport.js";

const windowsCli = async (env: NodeJS.ProcessEnv) => {
  const lookup = await createLookup(process.cwd(), await import("node:fs/promises"), await import("node:path"), "executable");
  return lookup.resolveCli(searchPath(env), true);
};

it.skipIf(process.platform === "win32")("only launches Unix helpers installed outside the working tree", async () => {
  const root = mkdtempSync(join(tmpdir(), "grad-path-"));
  const cwd = join(root, "checkout");
  const nested = join(cwd, "bin");
  const bin = join(root, "installed");
  const alias = join(root, "alias");
  try {
    mkdirSync(nested, { recursive: true });
    mkdirSync(bin);
    mkdirSync(alias);
    for (const dir of [cwd, nested, bin]) writeFileSync(join(dir, "grad"), "", { mode: 0o700 });
    symlinkSync(join(nested, "grad"), join(alias, "grad"));
    const selected = execFileSync(process.execPath, ["--input-type=module", "-", process.platform], {
      input: lookupProgram, cwd, encoding: "utf8", timeout: 5000,
      env: { PATH: ["", ".", "bin", cwd, nested, alias, bin].join(":") },
    });
    expect(selected).toBe(realpathSync.native(join(bin, "grad")));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

it.skipIf(process.platform === "win32")("accepts absolute installs below home or root unless working in a project", async () => {
  const home = mkdtempSync(join(tmpdir(), "grad-home-"));
  const bin = join(home, ".cargo", "bin");
  try {
    mkdirSync(bin, { recursive: true });
    for (const dir of [home, bin]) writeFileSync(join(dir, "grad"), "", { mode: 0o700 });
    const lookup = (cwd: string, path: string) => execFileSync(process.execPath, ["--input-type=module", "-", process.platform], {
      input: lookupProgram, cwd, encoding: "utf8", timeout: 5000, stdio: "pipe",
      env: { HOME: home, PATH: path },
    });
    const target = realpathSync.native(join(bin, "grad"));
    expect(lookup(home, [".", home, bin].join(":"))).toBe(target);
    expect(lookup("/", bin)).toBe(target);
    writeFileSync(join(home, "grad.toml"), "");
    expect(() => lookup(home, bin)).toThrow();
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

it("resolves the Windows helper only from absolute PATH entries outside the working directory", async () => {
  const root = mkdtempSync(join(tmpdir(), "grad-path-"));
  const cwd = join(root, "checkout");
  const nested = join(cwd, "node_modules", ".bin");
  const bin = join(root, "checkout-tools");
  try {
    mkdirSync(nested, { recursive: true });
    mkdirSync(bin);
    for (const dir of [cwd, nested, bin]) writeFileSync(join(dir, "grad.exe"), "");
    vi.spyOn(process, "cwd").mockReturnValue(cwd);
    const local = `.;${cwd};${nested}`;
    await expect(windowsCli({ Path: `${local};${bin}` })).resolves.toBe(realpathSync.native(join(bin, "grad.exe")));
    await expect(windowsCli({ PATH: local })).rejects.toThrow("unavailable");
    if (process.platform === "win32") {
      const rooted = "\\" + bin.slice(win32.parse(bin).root.length);
      await expect(windowsCli({ PATH: rooted })).rejects.toThrow("unavailable");
    }
  } finally {
    vi.restoreAllMocks();
    rmSync(root, { recursive: true, force: true });
  }
});

it("rejects a Windows PATH junction inside the checkout even when it points outside", async () => {
  const root = mkdtempSync(join(tmpdir(), "grad-junction-"));
  const cwd = join(root, "checkout");
  const bin = join(root, "external");
  const junction = join(cwd, "tools");
  try {
    mkdirSync(cwd);
    mkdirSync(bin);
    symlinkSync(bin, junction, "junction");
    writeFileSync(join(bin, "grad.exe"), "");
    vi.spyOn(process, "cwd").mockReturnValue(cwd);
    await expect(windowsCli({ PATH: junction })).rejects.toThrow("unavailable");
    await expect(windowsCli({ PATH: bin })).resolves.toBe(realpathSync.native(join(bin, "grad.exe")));
  } finally {
    vi.restoreAllMocks();
    rmSync(root, { recursive: true, force: true });
  }
});

it("kills a stalled Windows lookup without launching a late helper", async () => {
  const platform = process.platform;
  const { execFile } = await import("node:child_process");
  const lookup = execFile(process.execPath, ["-e", "setInterval(() => {}, 1000)"]);
  const exited = new Promise<void>((resolve) => lookup.once("close", () => resolve()));
  const spawn = vi.fn().mockReturnValue(lookup);
  vi.useFakeTimers();
  try {
    Object.defineProperty(process, "platform", { value: "win32" });
    vi.doMock("node:child_process", () => ({ execFile: spawn }));
    const baseURL = "https://training.example";
    const login = new CliLogin(baseURL, "work", "fixture-session");
    const transport = new Transport({ baseURL, login, maxRetries: 0, timeoutMs: 2000 });
    const request = transport.json({ method: "GET", path: "/v1/models" });
    const timedOut = expect(request).rejects.toMatchObject({ code: "timeout" });
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(1));
    expect(spawn.mock.calls[0]?.[0]).toBe(process.execPath);
    expect(spawn.mock.calls[0]?.[2].env).not.toHaveProperty("GRAD_SDK_PENDING_SESSION");
    await vi.advanceTimersByTimeAsync(2000);
    await timedOut;

    const shared = expect(login.token()).rejects.toMatchObject({ code: "login_unavailable" });
    await vi.advanceTimersByTimeAsync(65_000);
    await shared;
    expect(lookup.killed).toBe(true);
    await exited;
    spawn.mock.calls[0]?.[3](null, "C:/installed/grad.exe");
    await vi.advanceTimersByTimeAsync(1);
    expect(spawn).toHaveBeenCalledTimes(1);
  } finally {
    if (!lookup.killed) lookup.kill();
    Object.defineProperty(process, "platform", { value: platform });
    vi.doUnmock("node:child_process");
    vi.useRealTimers();
  }
});

const fakeChild = () => ({
  unref: vi.fn(), kill: vi.fn(), stdio: [], stdin: new PassThrough(), stdout: new PassThrough(),
});

it("keeps the packaged lookup independent of application transpiler helpers", { timeout: 120_000 }, async () => {
  const ts = await import("typescript");
  const root = mkdtempSync(join(tmpdir(), "grad-transpile-"));
  try {
    // Pack from clean sources so a previous build cannot mask a broken prepack.
    const sdk = fileURLToPath(new URL("../", import.meta.url));
    for (const name of ["package.json", "tsconfig.json", "tsconfig.build.json", "src", "embed-lookup-program.mjs"]) {
      cpSync(join(sdk, name), join(root, name), { recursive: true });
    }
    symlinkSync(join(sdk, "node_modules"), join(root, "node_modules"), "junction");
    execSync("npm pack --offline --ignore-scripts=false --silent", { cwd: root, timeout: 90_000 });
    const archive = readdirSync(root).find(name => name.endsWith(".tgz"));
    if (!archive) throw new Error("npm pack produced no SDK archive");
    execFileSync("tar", ["-xf", archive], { cwd: root });

    // A loader may lower async functions to calls to a module-scoped __awaiter.
    const dist = join(root, "package", "dist");
    for (const name of ["cli-lookup.js", "lookup-program.js"]) {
      const file = join(dist, name);
      writeFileSync(file, ts.transpileModule(readFileSync(file, "utf8"), {
        compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2016 },
      }).outputText);
    }
    const program = execFileSync(process.execPath, ["--input-type=module", "-"], {
      cwd: dist, input: 'import { lookupProgram } from "./lookup-program.js"; process.stdout.write(lookupProgram);',
    });
    const cwd = join(root, "checkout");
    const bin = join(root, "installed");
    mkdirSync(cwd);
    mkdirSync(bin);
    writeFileSync(join(cwd, "grad.exe"), "");
    writeFileSync(join(bin, "grad.exe"), "");
    const selected = execFileSync(process.execPath, ["--input-type=module", "-", "win32"], {
      input: program, cwd, encoding: "utf8", timeout: 5000,
      env: { PATH: [cwd, bin].join(";"), SystemRoot: process.env.SystemRoot },
    });
    expect(selected).toBe(realpathSync.native(join(bin, "grad.exe")));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

it("gives the Windows helper its own startup window after a slow lookup", async () => {
  const platform = process.platform;
  const lookup = fakeChild();
  const helper = fakeChild();
  const readFile = vi.fn(() => new Promise<never>(() => {}));
  const spawn = vi.fn().mockReturnValueOnce(lookup).mockReturnValueOnce(helper);
  vi.useFakeTimers();
  try {
    Object.defineProperty(process, "platform", { value: "win32" });
    vi.doMock("node:child_process", () => ({ execFile: spawn }));
    vi.doMock("node:fs/promises", () => ({ readFile }));
    const login = new CliLogin("https://training.example", "work", "fixture-session");
    const request = login.token();
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(1));
    expect(spawn.mock.calls[0]?.[1]).toEqual(["--input-type=module", "-", "win32"]);
    expect(readFile).not.toHaveBeenCalled();
    expect(lookup.stdin.read().toString()).toBe(lookupProgram);
    await vi.advanceTimersByTimeAsync(64_900);
    spawn.mock.calls[0]?.[3](null, "C:/installed/grad.exe");
    await vi.advanceTimersByTimeAsync(200);
    expect(spawn).toHaveBeenCalledTimes(2);
    expect(helper.kill).not.toHaveBeenCalled();
    helper.stdout.write("+");
    spawn.mock.calls[1]?.[3](null, '+{"access_token":"grada_test","expires_in":300}');
    await expect(request).resolves.toBe("grada_test");
  } finally {
    Object.defineProperty(process, "platform", { value: platform });
    vi.doUnmock("node:child_process");
    vi.doUnmock("node:fs/promises");
    vi.useRealTimers();
  }
});

it.each([
  ["lookup", { signal: "SIGKILL" }, true],
  ["lookup", { code: "ENOENT" }, false],
  ["helper", { code: "EAGAIN" }, true],
  ["helper", { code: "EMFILE" }, true],
  ["helper", { code: 2 }, false],
  ["helper", { code: 6 }, true],
  ["helper", { signal: "SIGSEGV" }, false],
  ["helper", { signal: "SIGTERM" }, true],
  ["helper", { signal: "SIGINT" }, true],
  ["helper", { signal: "SIGHUP" }, true],
] as const)("classifies %s startup failure %j for polling", async (stage, error, retry) => {
  const helper = fakeChild();
  const spawn = vi.fn().mockReturnValueOnce(fakeChild()).mockReturnValueOnce(helper);

  try {
    vi.doMock("node:child_process", () => ({ execFile: spawn }));
    const login = new CliLogin("https://training.example", "work", "fixture-session");
    const result = login.token().catch((err: unknown) => err);
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(1));

    if (stage === "helper") {
      spawn.mock.calls[0]?.[3](null, "/bin/grad");
      await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(2));
      helper.stdin.emit("error", Object.assign(new Error(), { code: "EPIPE" }));
    }
    spawn.mock.calls.at(-1)?.[3](error, "");

    expect(canReconnect(await result, false)).toBe(retry);
  } finally {
    vi.doUnmock("node:child_process");
  }
});

it("bounds a broken probe pipe without authorizing a late helper", async () => {
  const helper = fakeChild();
  const spawn = vi.fn().mockReturnValueOnce(fakeChild()).mockReturnValueOnce(helper);

  vi.useFakeTimers();
  try {
    vi.doMock("node:child_process", () => ({ execFile: spawn }));
    const login = new CliLogin("https://training.example", "work", "fixture-session");
    const result = login.token().catch((err: unknown) => err);

    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(1));
    spawn.mock.calls[0]?.[3](null, "/bin/grad");
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(2));

    helper.stdin.emit("error", Object.assign(new Error(), { code: "EPIPE" }));
    helper.stdout.write("+");
    expect(helper.stdin.read().toString()).toBe("?");
    expect(helper.kill).not.toHaveBeenCalled();

    await vi.advanceTimersByTimeAsync(1_000);
    expect(helper.kill).toHaveBeenCalledWith("SIGKILL");
    expect(canReconnect(await result, false)).toBe(true);
  } finally {
    vi.doUnmock("node:child_process");
    vi.useRealTimers();
  }
});

it.each([
  { failure: "startup", retry: "cooldown" },
  { failure: "read", retry: "401" },
  { failure: "broken pipe", retry: "expiry" },
  { failure: "timeout", retry: "cooldown" },
  { failure: "outage", retry: "cooldown" },
])("keeps a usable grant after $failure and retries on $retry", async ({ failure, retry }) => {
  const clock = vi.spyOn(performance, "now").mockReturnValue(0);
  const first = fakeChild();
  const second = fakeChild();
  const spawn = vi.fn().mockReturnValueOnce(fakeChild()).mockReturnValueOnce(first)
    .mockReturnValueOnce(fakeChild()).mockReturnValueOnce(second).mockImplementation(() => { throw new Error("offline"); });
  const platform = process.platform;
  try {
    Object.defineProperty(process, "platform", { value: "linux" });
    vi.doMock("node:child_process", () => ({ execFile: spawn }));
    const login = new CliLogin("https://training.example", "work", "fixture-session");
    login["exchange"] = vi.fn(login["exchange"].bind(login));
    const request = login.token();
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(1));
    spawn.mock.calls[0]?.[3](null, "/bin/grad");
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(2));
    first.stdout.write("+");
    spawn.mock.calls[1]?.[3](null, '+{"access_token":"grada_test","expires_in":25}');
    await expect(request).resolves.toBe("grada_test");
    await expect(login.token()).resolves.toBe("grada_test");
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(3));
    spawn.mock.calls[2]?.[3](null, "/bin/grad");
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(4));
    // The 25s grant stops being reusable at 20s, even if the failure came less than 5s ago.
    const failedAt = retry === "expiry" ? 16_000 : 10_000;
    clock.mockReturnValue(failedAt);
    if (failure === "startup") {
      spawn.mock.calls[3]?.[3](new Error("startup failed"), "");
    } else if (failure === "outage") {
      second.stdout.write("+");
      spawn.mock.calls[3]?.[3]({ code: 6 }, "+");
    } else if (failure === "read" || failure === "broken pipe") {
      second.stdout.write("+");
      second.stdout.emit("error", new Error("pipe failed"));
      spawn.mock.calls[3]?.[3](failure === "broken pipe" ? { code: 74 } : null, "+partial");
    } else {
      const timers = vi.spyOn(globalThis, "setTimeout");
      try {
        second.stdout.write("+");
        const stop = timers.mock.calls.find(([, ms]) => ms === 65_000)?.[0];
        if (typeof stop !== "function") throw new Error("missing exchange timer");
        stop();
        expect(second.kill).toHaveBeenCalledOnce();
      } finally {
        timers.mockRestore();
      }
    }
    await new Promise((resolve) => setImmediate(resolve));
    clock.mockReturnValue(retry === "expiry" ? 19_999 : failedAt + 4_999);
    await expect(login.token()).resolves.toBe("grada_test");
    expect(login["exchange"]).toHaveBeenCalledTimes(2);

    if (retry === "cooldown") {
      clock.mockReturnValue(failedAt + 5_000);
      await expect(login.token()).resolves.toBe("grada_test");
    } else {
      if (retry === "expiry") clock.mockReturnValue(20_000);
      await expect(login.token(retry === "401" ? "grada_test" : undefined)).rejects.toMatchObject({ code: "login_unavailable" });
    }
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(5));
  } finally {
    clock.mockRestore();
    Object.defineProperty(process, "platform", { value: platform });
    vi.doUnmock("node:child_process");
  }
});

it("checks Windows share aliases by identity even when checkout canonicalization is denied", async () => {
  const cwd = win32.normalize("//server/research/checkout");
  const alias = win32.normalize("//server/other/alias");
  const nested = win32.join(alias, "tools");
  const external = win32.normalize("C:/installed/bin");
  let denyCheckoutName = false;
  let denyAliasMetadata = false;
  try {
    vi.spyOn(process, "cwd").mockReturnValue(cwd);
    vi.doMock("node:path", () => win32);
    vi.doMock("node:fs/promises", () => ({
      realpath: async (path: string) => {
        if (path === cwd && denyCheckoutName) throw new Error("Cannot normalize checkout");
        return path;
      },
      stat: async (path: string) => {
        if (path === alias && denyAliasMetadata) throw Object.assign(new Error(), { code: "EACCES" });
        return { dev: 1n, ino: path === cwd || path === alias ? 1n : 2n, isFile: () => path.endsWith(".exe") };
      },
    }));
    await expect(windowsCli({ PATH: nested })).rejects.toThrow("unavailable");
    denyAliasMetadata = true;
    await expect(windowsCli({ PATH: nested })).rejects.toThrow("unavailable");
    denyCheckoutName = true;
    await expect(windowsCli({ PATH: external })).resolves.toBe(win32.join(external, "grad.exe"));
  } finally {
    vi.doUnmock("node:fs/promises");
    vi.doUnmock("node:path");
    vi.restoreAllMocks();
  }
});

it("finds a Windows helper without reading unrelated parent metadata", async () => {
  const root = mkdtempSync(join(tmpdir(), "grad-restricted-"));
  const cwd = join(root, "checkout");
  const bin = join(root, "installed", "bin");
  try {
    mkdirSync(cwd);
    mkdirSync(bin, { recursive: true });
    writeFileSync(join(bin, "grad.exe"), "");
    const executable = realpathSync.native(join(bin, "grad.exe"));
    const denied = realpathSync.native(join(root, "installed"));
    vi.spyOn(process, "cwd").mockReturnValue(cwd);
    vi.doMock("node:fs/promises", async () => {
      const fs = await vi.importActual<typeof import("node:fs/promises")>("node:fs/promises");
      return {
        ...fs,
        stat: async (path: string, options?: { bigint: true }) => {
          if (path === denied) throw Object.assign(new Error(), { code: "ERR_ACCESS_DENIED" });
          return fs.stat(path, options);
        },
      };
    });
    await expect(windowsCli({ PATH: realpathSync.native(bin) })).resolves.toBe(executable);
  } finally {
    vi.doUnmock("node:fs/promises");
    vi.restoreAllMocks();
    rmSync(root, { recursive: true, force: true });
  }
});

it("distinguishes case-only Windows helper directories when the filesystem does", async () => {
  const root = mkdtempSync(join(tmpdir(), "grad-case-"));
  const cwd = join(root, "checkout");
  const bin = join(root, "Checkout");
  try {
    mkdirSync(cwd);
    const sameDirectory = existsSync(bin);
    if (!sameDirectory) mkdirSync(bin);
    const executable = join(bin, "grad.exe");
    writeFileSync(executable, "");
    vi.spyOn(process, "cwd").mockReturnValue(cwd);
    if (sameDirectory) {
      await expect(windowsCli({ PATH: bin })).rejects.toThrow("unavailable");
    } else {
      await expect(windowsCli({ PATH: bin })).resolves.toBe(realpathSync.native(executable));
    }
  } finally {
    vi.restoreAllMocks();
    rmSync(root, { recursive: true, force: true });
  }
});

it("resolves Windows helper links only to external .exe files and returns the checked path", async ({ skip }) => {
  const root = mkdtempSync(join(tmpdir(), "grad-links-"));
  const cwd = join(root, "checkout");
  const bin = join(root, "bin");
  try {
    mkdirSync(join(cwd, "bin"), { recursive: true });
    mkdirSync(bin);
    vi.spyOn(process, "cwd").mockReturnValue(cwd);
    const executable = join(root, "installed.EXE");
    const link = (target: string, dir: string) => {
      writeFileSync(target, "");
      try {
        symlinkSync(target, join(dir, "grad.exe"), "file");
      } catch (error) {
        if (process.platform === "win32" && (error as NodeJS.ErrnoException).code === "EPERM") {
          skip("Creating file symlinks requires Windows Developer Mode or symlink privileges");
        }
        throw error;
      }
    };
    link(executable, bin);
    const expected = realpathSync.native(executable);
    await expect(windowsCli({ PATH: bin })).resolves.toBe(expected);
    for (const target of [
      join(cwd, "grad.exe"), join(cwd, "bin", "grad.exe"),
      join(root, "shim.CMD"), join(root, "shim.bat"), join(root, "shim.ps1"), join(root, "shim.com"),
    ]) {
      const shim = mkdtempSync(join(root, "shim-"));
      link(target, shim);
      await expect(windowsCli({ PATH: `${shim};${bin}` })).resolves.toBe(expected);
    }
  } finally {
    vi.restoreAllMocks();
    rmSync(root, { recursive: true, force: true });
  }
});

it("aborts one login waiter without cancelling the shared exchange", async () => {
  let issue!: (token: string) => void;
  const pending = new Promise<string>((resolve) => { issue = resolve; });
  const token = vi.fn(() => pending);
  const fetch = vi.fn(async () => Response.json({ data: [] }));
  const transport = new Transport({ baseURL: "https://training.example", login: { token }, fetch });
  const controller = new AbortController();
  const spec = { method: "GET", path: "/v1/models" };
  const first = transport.json(spec, { signal: controller.signal });
  const second = transport.json(spec);
  await vi.waitFor(() => expect(token).toHaveBeenCalledTimes(2));
  controller.abort();
  await expect(first).rejects.toMatchObject({ code: "aborted" });
  expect(fetch).not.toHaveBeenCalled();
  issue("grada_shared");
  await expect(second).resolves.toEqual({ data: [] });
  expect(fetch).toHaveBeenCalledTimes(1);
});

it("counts login towards the metadata deadline without cancelling another waiter", async () => {
  let issue!: (token: string) => void;
  const pending = new Promise<string>((resolve) => { issue = resolve; });
  const fetch = vi.fn(async () => Response.json({ data: [] }));
  const transport = new Transport({ baseURL: "https://training.example", login: { token: () => pending }, fetch });
  const spec = { method: "GET", path: "/v1/models" };
  const other = transport.json(spec);
  await expect(transport.json(spec, { timeoutMs: 20, maxRetries: 0 })).rejects.toMatchObject({ code: "timeout" });
  expect(fetch).not.toHaveBeenCalled();
  issue("grada_shared");
  await expect(other).resolves.toEqual({ data: [] });
  expect(fetch).toHaveBeenCalledTimes(1);
});

it.each(["GET", "POST"])("retries a %s after a login timeout before fetch and reuses the pending grant", async (method) => {
  let issue!: (token: string) => void;
  const pending = new Promise<string>((resolve) => { issue = resolve; });
  const token = vi.fn(() => pending);
  const fetch = vi.fn(async () => Response.json({ data: [] }));
  const sleep = vi.fn(async () => { issue("grada_shared"); });
  const transport = new Transport({ baseURL: "https://training.example", login: { token }, fetch, sleep });

  const request = transport.json({ method, path: "/v1/models" }, { timeoutMs: 20, maxRetries: 1 });
  await expect(request).resolves.toEqual({ data: [] });
  expect(sleep).toHaveBeenCalledTimes(1);
  expect(token).toHaveBeenCalledTimes(2);
  expect(fetch).toHaveBeenCalledTimes(1);
});

it("does not retry a login timeout when retries are disabled", async () => {
  const token = vi.fn(() => new Promise<string>(() => {}));
  const fetch = vi.fn(async () => Response.json({}));
  const sleep = vi.fn(async () => {});
  const transport = new Transport({ baseURL: "https://training.example", login: { token }, fetch, sleep });

  const request = transport.json({ method: "POST", path: "/v1/runs" }, { timeoutMs: 20, maxRetries: 0 });
  await expect(request).rejects.toMatchObject({ code: "timeout" });
  expect(sleep).not.toHaveBeenCalled();
  expect(fetch).not.toHaveBeenCalled();
});

it.each([false, true])("respects POST idempotency when renewal times out after a 401 (keyed=%s)", async (keyed) => {
  const clock = vi.spyOn(performance, "now").mockReturnValue(0);
  try {
    const token = vi.fn(async () => "grada_fresh")
      .mockResolvedValueOnce("grada_first")
      .mockImplementationOnce(async () => {
        clock.mockReturnValue(5001);
        return "grada_fresh";
      });
    const fetch = vi.fn(async () => Response.json({ ok: true }))
      .mockResolvedValueOnce(new Response(null, { status: 401 }));
    const sleep = vi.fn(async () => {});
    const transport = new Transport({ baseURL: "https://training.example", login: { token }, fetch, sleep });
    const request = transport.json({ method: "POST", path: "/v1/runs", idempotent: keyed }, { timeoutMs: 5000, maxRetries: 1 });

    if (keyed) {
      await expect(request).resolves.toEqual({ ok: true });
    } else {
      await expect(request).rejects.toMatchObject({ code: "timeout" });
    }
    expect(fetch).toHaveBeenCalledTimes(keyed ? 2 : 1);
    expect(sleep).toHaveBeenCalledTimes(keyed ? 1 : 0);
  } finally {
    clock.mockRestore();
  }
});

it("replays a 401 without waiting for an open response clone to close", async () => {
  const response = new Response(new ReadableStream<Uint8Array>(), { status: 401 });
  const clone = response.clone();
  const token = vi.fn(async () => "grada_fresh").mockResolvedValueOnce("grada_old");
  const fetch = vi.fn(async () => Response.json({ ok: true })).mockResolvedValueOnce(response);
  const transport = new Transport({ baseURL: "https://training.example", login: { token }, fetch });
  try {
    await expect(transport.json({ method: "GET", path: "/v1/models" }, { maxRetries: 0, timeoutMs: 1000 }))
      .resolves.toEqual({ ok: true });
    expect(token).toHaveBeenLastCalledWith("grada_old", expect.any(AbortSignal));
    expect(response.bodyUsed).toBe(true);
  } finally {
    void clone.body?.cancel().catch(() => undefined);
  }
});

it("does not start a fresh login budget for a 401 replay", async () => {
  const clock = vi.spyOn(performance, "now").mockReturnValue(0);
  const reject = vi.fn();
  try {
    const token = vi.fn(async () => "grada_first");
    const fetch = vi.fn(async () => {
      clock.mockReturnValue(5001);
      return new Response(null, { status: 401 });
    });
    const transport = new Transport({ baseURL: "https://training.example", login: { token, reject }, fetch });
    await expect(transport.json({ method: "GET", path: "/v1/models" }, { timeoutMs: 5000, maxRetries: 0 }))
      .rejects.toMatchObject({ code: "timeout" });
    expect(token).toHaveBeenCalledTimes(1);
    expect(reject).toHaveBeenCalledWith("grada_first");
    expect(fetch).toHaveBeenCalledTimes(1);
  } finally {
    clock.mockRestore();
  }
});

it.skipIf(process.platform === "win32").each(["linux", "darwin"])(
  "filters library paths before starting either login process on %s", async platform => {
    const original = process.platform;
    const root = mkdtempSync(join(tmpdir(), "grad-libs-"));
    const cwd = join(root, "checkout");
    const nested = join(cwd, "lib");
    const lib = join(root, "installed");
    const alias = join(root, "alias");
    const external = join(root, "external");
    const name = platform === "linux" ? "LD_LIBRARY_PATH" : "DYLD_LIBRARY_PATH";
    const helper = fakeChild();
    const spawn = vi.fn().mockReturnValueOnce(fakeChild()).mockReturnValueOnce(helper);
    try {
      mkdirSync(nested, { recursive: true });
      mkdirSync(lib);
      symlinkSync(nested, alias);
      const ambiguous = join(root, "bad:path");
      mkdirSync(ambiguous);
      symlinkSync(ambiguous, join(root, "ambiguous"));
      symlinkSync(lib, external);
      symlinkSync(lib, join(cwd, "out"));
      vi.spyOn(process, "cwd").mockReturnValue(cwd);
      Object.defineProperty(process, "platform", { value: platform });
      vi.doMock("node:child_process", () => ({ execFile: spawn }));
      const entries = ["", ".", "lib", cwd, nested, alias, join(cwd, "out"), join(root, "ambiguous"), external, ""];
      // A CLI can be installed beneath HOME. Loader paths must still be external.
      vi.stubEnv("HOME", cwd);
      vi.stubEnv(name, entries.join(platform === "linux" ? ";" : ":"));
      vi.stubEnv("DYLD_FALLBACK_LIBRARY_PATH", nested);
      await expect(libraryPaths("/", process.env)).resolves.toEqual({});
      vi.stubEnv("NODE_OPTIONS", "--no-warnings");
      vi.stubEnv("GRAD_SDK_PENDING_SESSION", "fixture-session");

      const request = new CliLogin("https://training.example", "work", "fixture-session").token();
      await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(1));
      const lookupEnv = spawn.mock.calls[0]?.[2].env;
      spawn.mock.calls[0]?.[3](null, "/bin/grad");
      await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(2));
      helper.stdout.write("+");
      spawn.mock.calls[1]?.[3](null, '+{"access_token":"grada_test","expires_in":300}');
      await expect(request).resolves.toBe("grada_test");
      expect(lookupEnv).toEqual({ PATH: process.env.PATH, HOME: process.env.HOME, [name]: realpathSync.native(lib) });
      const cliEnv = spawn.mock.calls[1]?.[2].env;
      expect(cliEnv[name]).toBe(realpathSync.native(lib));
      expect(cliEnv.DYLD_FALLBACK_LIBRARY_PATH).toBeUndefined();
    } finally {
      vi.restoreAllMocks();
      vi.unstubAllEnvs();
      Object.defineProperty(process, "platform", { value: original });
      vi.doUnmock("node:child_process");
      rmSync(root, { recursive: true, force: true });
    }
  },
);

it.each([
  { phase: "setup", late: false },
  { phase: "waiting for readiness", late: true },
])("measures CLI startup from timer activation with slow $phase", async ({ late }) => {
  const platform = process.platform;
  const helper = fakeChild();
  const clock = vi.spyOn(performance, "now").mockReturnValue(0);
  const spawn = vi.fn().mockReturnValueOnce(fakeChild()).mockImplementationOnce(() => {
    if (!late) clock.mockReturnValue(65_001);
    return helper;
  });
  try {
    Object.defineProperty(process, "platform", { value: "linux" });
    vi.doMock("node:child_process", () => ({ execFile: spawn }));
    const request = new CliLogin("https://training.example", "work", "fixture-session").token();
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(1));
    spawn.mock.calls[0]?.[3](null, "/bin/grad");
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledTimes(2));
    expect(spawn.mock.calls[1]?.[0]).toBe("/bin/grad");
    expect(helper.stdin.read().toString()).toBe("?");

    // Deliver readiness before the event loop dispatches the overdue timer.
    if (late) clock.mockReturnValue(65_001);
    helper.stdout.write("+");
    if (late) {
      expect(helper.stdin.read()).toBeNull();
      expect(helper.kill).toHaveBeenCalledOnce();
      await expect(request).rejects.toMatchObject({ code: "login_unavailable" });
    } else {
      expect(helper.stdin.read().toString()).toBe("!");
      spawn.mock.calls[1]?.[3](null, '+{"access_token":"grada_short","expires_in":10}');
      await expect(request).resolves.toBe("grada_short");
    }
  } finally {
    clock.mockRestore();
    vi.unstubAllEnvs();
    Object.defineProperty(process, "platform", { value: platform });
    vi.doUnmock("node:child_process");
  }
});

it.skipIf(process.platform === "win32")("joins a replacement already running when a shared grant is rejected", async () => {
  const home = mkdtempSync(join(tmpdir(), "grad-replacement-"));
  const baseURL = "https://training.example";
  try {
    vi.stubEnv("XDG_CONFIG_HOME", home);
    vi.stubEnv("TEST_GRAD_URL", baseURL);
    vi.stubEnv("PATH", resolve("../../spec/fixtures/auth/cli") + ":/bin:/usr/bin");
    writeFileSync(join(home, "exchange"), "short");
    const login = new CliLogin(baseURL, "work", "fixture-session");
    const exchange = login["exchange"].bind(login);
    let replacement: Promise<string> | undefined;
    login["exchange"] = vi.fn(() => {
      const result = exchange();
      // Deliver a concurrent 401 after publication but before waiters resume.
      void result.then(token => {
        if (token === "grada_rejected") queueMicrotask(() => { replacement = login.token(token); });
      });
      return result;
    });

    await expect(Promise.all([login.token(), login.token()])).resolves.toEqual(["grada_current", "grada_current"]);
    await expect(replacement).resolves.toBe("grada_current");
    expect(login["exchange"]).toHaveBeenCalledTimes(2);
  } finally {
    vi.unstubAllEnvs();
    rmSync(home, { recursive: true, force: true });
  }
});

it.skipIf(process.platform === "win32")("serves short requests while one proactive CLI renewal is paused", async () => {
  const home = mkdtempSync(join(tmpdir(), "grad-proactive-"));
  const timers = vi.spyOn(globalThis, "setTimeout");
  const state = join(home, "exchange");
  const baseURL = "https://training.example";
  try {
    vi.stubEnv("XDG_CONFIG_HOME", home);
    vi.stubEnv("TEST_GRAD_URL", baseURL);
    vi.stubEnv("PATH", resolve("../../spec/fixtures/auth/cli") + ":/bin:/usr/bin");
    writeFileSync(state, "early");
    const login = new CliLogin(baseURL, "work", "fixture-session");
    const original = await login.token();
    writeFileSync(state, "pause");
    const fetch = vi.fn(async (_input: unknown, init?: RequestInit) => {
      expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer " + original);
      return Response.json({ data: [] });
    });
    const transport = new Transport({ baseURL, login, fetch, timeoutMs: 500, maxRetries: 0 });
    const spec = { method: "GET", path: "/v1/models" };
    await transport.json(spec);
    await vi.waitFor(() => expect(existsSync(state + ".started")).toBe(true));
    await transport.json(spec);
    expect(fetch).toHaveBeenCalledTimes(2);
    const index = timers.mock.calls.map(([, ms]) => ms).lastIndexOf(65_000);
    const timer = timers.mock.results[index]?.value as NodeJS.Timeout;
    expect(timer.hasRef()).toBe(false);

    login.reject(original);
    const controller = new AbortController();
    const cancelled = transport.json(spec, { signal: controller.signal });
    await vi.waitFor(() => expect(timer.hasRef()).toBe(true));
    controller.abort();
    await expect(cancelled).rejects.toMatchObject({ code: "aborted" });
    expect(timer.hasRef()).toBe(false);

    const waiting = login.token(original);
    expect(timer.hasRef()).toBe(true);
    writeFileSync(state + ".continue", "");
    await expect(waiting).resolves.toBe("grada_rotated");
  } finally {
    timers.mockRestore();
    writeFileSync(state + ".continue", "");
    vi.unstubAllEnvs();
    rmSync(home, { recursive: true, force: true });
  }
});

it.skipIf(process.platform === "win32")("retries temporary renewal outages during polling and initial stream opens", async () => {
  const home = mkdtempSync(join(tmpdir(), "grad-poll-"));
  const state = join(home, "exchange");
  const url = "https://training.example";
  try {
    vi.stubEnv("XDG_CONFIG_HOME", home);
    vi.stubEnv("TEST_GRAD_URL", url);
    vi.stubEnv("PATH", resolve("../../spec/fixtures/auth/cli") + ":/bin:/usr/bin");
    for (const failure of ["outage", "broken-pipe", "invalid", "denied"]) {
      const login = new CliLogin(url, "work", "fixture-session");
      writeFileSync(state, failure);
      const retry = failure === "outage" || failure === "broken-pipe";
      const error = await login.token().catch((err: unknown) => err);
      expect(error).toMatchObject({ code: "login_unavailable" });
      expect(canReconnect(error, false)).toBe(retry);
      expect(canReconnect(error, true)).toBe(retry);

      const sleep = vi.fn(async () => { writeFileSync(state, "early"); });
      const wait = pollUntil("grant", () => login.token(), () => true, { timeoutMs: 2000 }, { sleep, now: Date.now });
      if (retry) await expect(wait).resolves.toBe("grada_near");
      else await expect(wait).rejects.toMatchObject({ code: "login_unavailable" });
      expect(sleep).toHaveBeenCalledTimes(retry ? 1 : 0);
    }
  } finally {
    vi.unstubAllEnvs();
    rmSync(home, { recursive: true, force: true });
  }
});

it.skipIf(process.platform === "win32")("stops reusing the cached grant on refusal, rejection or expiry", async () => {
  const home = mkdtempSync(join(tmpdir(), "grad-renew-"));
  const state = join(home, "exchange");
  const url = "https://training.example";
  try {
    vi.stubEnv("XDG_CONFIG_HOME", home);
    vi.stubEnv("TEST_GRAD_URL", url);
    vi.stubEnv("PATH", resolve("../../spec/fixtures/auth/cli") + ":/bin:/usr/bin");
    for (const failure of ["invalid", "denied", "rejected", "expired"]) {
      const login = new CliLogin(url, "work", "fixture-session");
      writeFileSync(state, failure === "expired" ? "last" : "early");
      const original = await login.token();
      writeFileSync(state, failure === "rejected" || failure === "expired" ? "outage" : failure);
      if (failure === "invalid" || failure === "denied") {
        await expect(login.token()).resolves.toBe(original);
        // Once the background refusal arrives, the previous grant is gone.
        await vi.waitFor(async () => {
          await expect(login.token()).rejects.toMatchObject({ code: "login_unavailable" });
        });
      } else {
        await expect(login.token(failure === "rejected" ? original : undefined)).rejects.toMatchObject({ code: "login_unavailable" });
      }
      if (failure === "denied") {
        // The outstanding request receives its 401 after the cache was cleared.
        login.reject(original);
        login.reject("grada_older"); // A delayed 401 must not undo the newer rejection.
        writeFileSync(state, "early");
        await expect(login.token()).rejects.toMatchObject({ code: "login_unavailable" });
      }
      writeFileSync(state, "outage");
      await expect(login.token()).rejects.toMatchObject({ code: "login_unavailable" });
    }
  } finally {
    vi.unstubAllEnvs();
    rmSync(home, { recursive: true, force: true });
  }
});

it.skipIf(process.platform === "win32")("evicts a rejected replay grant before a later outage", async () => {
  const home = mkdtempSync(join(tmpdir(), "grad-reject-"));
  const baseURL = "https://training.example";
  try {
    vi.stubEnv("XDG_CONFIG_HOME", home);
    vi.stubEnv("TEST_GRAD_URL", baseURL);
    vi.stubEnv("PATH", resolve("../../spec/fixtures/auth/cli") + ":/bin:/usr/bin");
    writeFileSync(join(home, "exchange"), "double");
    const login = new CliLogin(baseURL, "work", "fixture-session");
    const fetch = vi.fn(async () => new Response(null, { status: 401 }));
    const transport = new Transport({ baseURL, login, fetch });
    const spec = { method: "GET", path: "/v1/models" };
    await expect(transport.json(spec)).rejects.toMatchObject({ status: 401 });
    await expect(transport.json(spec)).rejects.toMatchObject({ code: "login_unavailable" });
    expect(fetch).toHaveBeenCalledTimes(2);
  } finally {
    vi.unstubAllEnvs();
    rmSync(home, { recursive: true, force: true });
  }
});

it.skipIf(process.platform === "win32")("rejects a cold CLI login before the decision fallback deadline", async () => {
  const home = mkdtempSync(join(tmpdir(), "grad-decision-"));
  const fetch = vi.fn<typeof globalThis.fetch>();
  try {
    for (const key of ["GRADIATED_API_KEY", "GRAD_API_KEY", "GRADIATED_PROFILE", "GRADIATED_BASE_URL"]) {
      vi.stubEnv(key, undefined);
    }
    vi.stubEnv("XDG_CONFIG_HOME", home);
    mkdirSync(join(home, "gradiated"));
    writeFileSync(join(home, "gradiated/config.json"), JSON.stringify({
      profiles: { default: { base_url: "https://training.example", oauth_session_id: "fixture-session" } },
    }));
    const schema = { type: "object", properties: { flag: { type: "boolean" } }, required: ["flag"] };
    const decision = new Grad({ fetch }).decision("model", { schema });
    await decision.questions();
    vi.useFakeTimers();
    const result = decision.decide("hello", { timeoutMs: 1, default: { flag: false } });
    // Let decide() resume after schema validation, but keep the profile read pending.
    await Promise.resolve();
    vi.advanceTimersByTime(2);
    await expect(result).rejects.toMatchObject({ code: "api_key_required" });
    expect(fetch).not.toHaveBeenCalled();
  } finally {
    vi.useRealTimers();
    vi.unstubAllEnvs();
    rmSync(home, { recursive: true, force: true });
  }
});

it.skipIf(process.platform === "win32")("renews a CLI login at expiry and once on 401", async () => {
  const home = mkdtempSync(join(tmpdir(), "grad-login-"));
  const url = "https://training.example/TeamA//v1";
  const seen: (string | null)[] = [];
  try {
    for (const name of ["GRADIATED_API_KEY", "GRAD_API_KEY", "GRADIATED_PROFILE", "GRADIATED_BASE_URL"]) {
      vi.stubEnv(name, undefined);
    }
    vi.stubEnv("XDG_CONFIG_HOME", home);
    vi.stubEnv("TEST_GRAD_URL", "https://training.example/TeamA/");
    vi.stubEnv("GRADIATED_BASE_URL", url.replace("https:", "HtTpS:"));
    vi.stubEnv("PATH", resolve("../../spec/fixtures/auth/cli") + ":/bin:/usr/bin");
    mkdirSync(join(home, "gradiated"));
    writeFileSync(join(home, "gradiated/config.json"), JSON.stringify({
      default_profile: "work", profiles: { work: { base_url: url, oauth_session_id: "fixture-session" } },
    }));
    const fetch = (async (input, init) => {
      expect(String(input)).toBe(url + "/base-models");
      const auth = new Headers(init?.headers).get("authorization");
      seen.push(auth);
      return Response.json({ data: [] }, { status: auth === "Bearer grada_rejected" ? 401 : 200 });
    }) as typeof globalThis.fetch;
    writeFileSync(join(home, "exchange"), "guard");
    const client = new Grad({ fetch, maxRetries: 0 });
    // Advance past the selection timeout while the first profile read is still pending.
    vi.useFakeTimers();
    try {
      const cold = client.router("model", { fallback: "a", timeoutMs: 1 });
      const selection = cold.select([{ role: "user", content: "hello" }]);
      vi.advanceTimersByTime(2);
      await expect(selection).rejects.toMatchObject({ code: "api_key_required" });
    } finally {
      vi.useRealTimers();
    }
    expect((await client.config()).apiKeySource).toBe("login");
    for (const router of [
      client.router("acme/model", { fallback: "a", candidates: ["a", "b"] }),
      client.router("model", { fallback: "a" }),
      client.router("model"),
    ]) {
      for (const strict of [false, true]) {
        await expect(router.select([{ role: "user", content: "hello" }], { strict }))
          .rejects.toMatchObject({ code: "api_key_required" });
      }
    }
    await expect(client.model("acme/model").versions()).rejects.toMatchObject({ code: "api_key_required" });
    expect(seen).toEqual([]);
    expect(readFileSync(join(home, "exchange"), "utf8")).toBe("guard");
    const other = new Grad({ fetch, baseURL: url.toLowerCase() });
    expect((await other.config()).apiKeySource).toBe("none");
    for (let i = 0; i < 3; i++) await client.models.list();
    await new Grad({ fetch, apiKey: "grad_key" }).models.list();
    await expect(new Grad({ fetch }).models.list()).rejects.toMatchObject({
      code: "login_unavailable", message: expect.stringMatching(/grad --version.*upgrade.*grad login/),
    });
    expect(seen).toEqual(["Bearer grada_short", "Bearer grada_rejected", "Bearer grada_current", "Bearer grada_current", "Bearer grad_key"]);
  } finally {
    vi.unstubAllEnvs();
    rmSync(home, { recursive: true, force: true });
  }
});

it("requires a workspace key before using inference or workspace routes", async () => {
  const token = vi.fn();
  const fetch = vi.fn();
  const transport = new Transport({ baseURL: "https://training.example", login: { token }, fetch });
  for (const path of ["/v1/systemone", "/api/v1/credentials/current"]) {
    await expect(transport.json({ method: "POST", path })).rejects.toMatchObject({
      code: "api_key_required", message: expect.stringContaining("GRADIATED_API_KEY"),
    });
  }
  expect(token).not.toHaveBeenCalled();
  expect(fetch).not.toHaveBeenCalled();
});

it.each([
  ["/api/v1/credentials/current", false],
  ["/team/api/v1/workspaces", false],
  ["/team/v1/systemone", false],
  ["/team/v1/deployments/identity", false],
  ["/team/v1/keys", false],
  ["/team/v1/runs/plan", false],
  ["/team/v1/evals/plan", false],
  ["/team/v1/trainers/t1/ops/wait", false],
  ["/team/v1/artifacts/model@latest", true],
  ["/team/v1/artifacts/model%40latest", true],
  ["/team/v1/artifacts/a%2Fb%40latest", false],
  ["/team/v1/runs/plan-1", true],
  ["/team/v1/trainers/t1/ops/wait-1", true],
  ["/team/v1/runs/r1/unlisted", false],
  ["/team/v1/runs/x%2Fy", false],
  ["/team/v1/runs", true],
  ["/team/v1/runs/run-1/metrics?limit=10", true],
] as const)(
  "checks the grant scope before following a redirect to %s", async (location, allowed) => {
    const token = vi.fn(async () => "grada_fixture");
    const fetch = vi.fn().mockResolvedValueOnce(new Response(null, { status: 302, headers: { location } }))
      .mockResolvedValueOnce(Response.json({ data: [] }));
    const transport = new Transport({ baseURL: "https://training.example/team", login: { token }, fetch });
    const request = transport.json({ method: "GET", path: "/v1/models" });
    if (allowed) await expect(request).resolves.toEqual({ data: [] });
    else await expect(request).rejects.toMatchObject({ code: "api_key_required" });
    expect(token).toHaveBeenCalledTimes(allowed ? 2 : 1);
    expect(fetch).toHaveBeenCalledTimes(allowed ? 2 : 1);
  },
);
