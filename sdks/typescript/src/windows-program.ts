import { resolveWindowsCli } from "./windows-lookup.js";

// The package build freezes this program before consumer loaders can rewrite
// the resolver. Pass PATH separately so it can never become part of the code.
export const windowsLookupProgram: string =
  `process.stdout.write(await (${resolveWindowsCli})(process.env.PATH, await import("node:fs/promises"), await import("node:path")));`;
