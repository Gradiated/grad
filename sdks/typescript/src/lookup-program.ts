import { resolveCli } from "./cli-lookup.js";

// The package build freezes this program before consumer loaders can rewrite
// the resolver. Pass PATH separately so it can never become part of the code.
export const lookupProgram: string =
  `process.stdout.write(await (${resolveCli})(process.env.PATH, await import("node:fs/promises"), await import("node:path"), process.argv[2] === "win32"));`;
