// Node workers can inherit a case-sensitive copy of the Windows environment.
export const searchPath = (env: NodeJS.ProcessEnv) =>
  env.PATH ?? Object.entries(env).find(([key]) => key.toLowerCase() === "path")?.[1] ?? "";

// This function runs in a separate Node process. Keep it independent of the
// parent module, including any imports rewritten by a loader or a bundler.
export const createLookup = async (
  cwd: string,
  fs: typeof import("node:fs/promises"),
  { dirname, isAbsolute, join, parse, relative, resolve, sep }: typeof import("node:path"),
  purpose: "executable" | "library",
) => {
  const { realpath, stat } = fs;
  const identity = await stat(cwd, { bigint: true });

  const allowsNestedInstall = async (): Promise<boolean> => {
    const home = process.platform === "win32" ? process.env.USERPROFILE : process.env.HOME;
    if (dirname(cwd) !== cwd || cwd.startsWith("\\\\")) {
      if (!home || !isAbsolute(home)) return false;
      const user = await stat(home, { bigint: true });
      if (user.dev !== identity.dev || user.ino !== identity.ino) return false;
    }
    for (const marker of [".git", "grad.toml"]) {
      try {
        await fs.lstat(join(cwd, marker));
        return false;
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "ENOENT") return false;
      }
    }
    return true;
  };

  // Separate shares can expose the same directory under unrelated names.
  const outsideCheckout = async (dir: string, canonical: boolean): Promise<boolean> => {
    let ancestor = dir;
    for (;;) {
      try {
        const current = await stat(ancestor, { bigint: true });
        if (current.dev === identity.dev && current.ino === identity.ino) {
          return purpose === "executable" && ancestor !== dir && allowsNestedInstall();
        }
      } catch (error) {
        // Restricted processes may read an installation but not its parents.
        // Only disjoint canonical paths on the same root can settle that case.
        if (!canonical || ancestor === dir) return false;
        const code = (error as NodeJS.ErrnoException).code;
        if (code !== "ERR_ACCESS_DENIED" && code !== "EACCES" && code !== "EPERM") return false;
        const root = await realpath(cwd);
        if (parse(root).root !== parse(dir).root) return false;
        const suffix = relative(root, dir);
        return suffix === ".." || suffix.startsWith(".." + sep);
      }
      const parent = dirname(ancestor);
      if (parent === ancestor) return true;
      ancestor = parent;
    }
  };

  const externalDirectory = async (original: string) => {
    const dir = await realpath(original);
    if (original !== dir && !(await outsideCheckout(original, false))) return undefined;
    return await outsideCheckout(dir, true) ? dir : undefined;
  };

  const resolveCli = async (path: string, windows: boolean): Promise<string> => {
    for (const entry of path.split(windows ? ";" : ":")) {
      const directory = windows ? entry.replace(/^"|"$/g, "") : entry;
      if (!isAbsolute(directory) || (process.platform === "win32" && parse(directory).root.length <= 1)) continue;
      try {
        const dir = await externalDirectory(windows ? resolve(directory) : directory);
        if (!dir) continue;
        const target = await realpath(join(dir, windows ? "grad.exe" : "grad"));
        if (windows && !/\.exe$/i.test(target)) continue;
        if (!windows) await fs.access(target, fs.constants.X_OK);
        const targetDir = dirname(target);
        if (targetDir !== dir && !(await outsideCheckout(targetDir, true))) continue;
        // Launch the checked path even if the PATH entry or link is redirected later.
        if ((await stat(target)).isFile()) return target;
      } catch {
        // Ignore missing PATH entries.
      }
    }
    throw new Error("Grad CLI unavailable");
  };

  return { externalDirectory, resolveCli };
};

export const libraryPaths = async (cwd: string, env: NodeJS.ProcessEnv): Promise<NodeJS.ProcessEnv> => {
  const keys = process.platform === "darwin" ? ["DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"] : ["LD_LIBRARY_PATH"];
  const safe: NodeJS.ProcessEnv = {};
  if (process.platform === "win32" || !keys.some(key => env[key])) return safe;

  const fs = await import("node:fs/promises");
  const { externalDirectory } = await createLookup(cwd, fs, await import("node:path"), "library");
  for (const key of keys) {
    const dirs = new Set<string>();
    for (const entry of env[key]?.split(key === "LD_LIBRARY_PATH" ? /[:;]/ : ":") ?? []) {
      if (!entry.startsWith("/") || entry.includes("$")) continue;
      try {
        const dir = await externalDirectory(entry);
        // Link targets can introduce new separators or loader substitutions.
        if (dir && !/[:;$]/.test(dir) && (await fs.stat(dir)).isDirectory()) dirs.add(dir);
      } catch {
        // Never forward an unverifiable entry, even as an empty component.
      }
    }
    if (dirs.size) safe[key] = [...dirs].join(":");
  }
  return safe;
};
