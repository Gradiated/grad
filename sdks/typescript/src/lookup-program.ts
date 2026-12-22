import { createLookup } from "./cli-lookup.js";

// The package build freezes this program before consumer loaders can rewrite
// the resolver. Pass PATH separately so it can never become part of the code.
export const lookupProgram: string =
  `const lookup = await (${createLookup})(process.cwd(), await import("node:fs/promises"), await import("node:path"), "executable");
process.stdout.write(await lookup.resolveCli(process.env.PATH, process.argv[2] === "win32"));`;
