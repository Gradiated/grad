// Node workers can inherit a case-sensitive copy of the Windows environment.
export const searchPath = (env: NodeJS.ProcessEnv) =>
  env.PATH ?? Object.entries(env).find(([key]) => key.toLowerCase() === "path")?.[1] ?? "";

// This function runs in a separate Node process. Keep it independent of the
// parent module, including any imports rewritten by a loader or a bundler.
export const resolveWindowsCli = async (
  path: string,
  { realpath, stat }: typeof import("node:fs/promises"),
  { dirname, isAbsolute, join, parse, relative, resolve, sep }: typeof import("node:path"),
): Promise<string> => {
  const cwd = process.cwd();
  const identity = await stat(cwd, { bigint: true });

  // Separate shares can expose the same directory under unrelated names.
  const outsideCheckout = async (dir: string, canonical: boolean): Promise<boolean> => {
    let ancestor = dir;
    for (;;) {
      try {
        const current = await stat(ancestor, { bigint: true });
        if (current.dev === identity.dev && current.ino === identity.ino) return false;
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

  for (const entry of path.split(";")) {
    const directory = entry.replace(/^"|"$/g, "");
    if (!isAbsolute(directory) || (process.platform === "win32" && parse(directory).root.length <= 1)) continue;
    try {
      const original = resolve(directory);
      const dir = await realpath(original);
      const target = await realpath(join(dir, "grad.exe"));
      if (!/\.exe$/i.test(target)) continue;
      // Check both sides of directory junctions and executable links.
      if (original !== dir && !(await outsideCheckout(original, false))) continue;
      if (!(await outsideCheckout(dir, true))) continue;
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

// Only SDK code goes into the program. PATH is passed separately in the environment.
export const windowsLookupProgram = () =>
  `process.stdout.write(await (${resolveWindowsCli})(process.env.PATH, await import("node:fs/promises"), await import("node:path")));`;
