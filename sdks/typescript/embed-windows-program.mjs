import { writeFile } from "node:fs/promises";
import { windowsLookupProgram } from "./dist/windows-program.js";

// Store a literal so application loaders cannot inject references to their own helpers.
await writeFile(
  new URL("./dist/windows-program.js", import.meta.url),
  `export const windowsLookupProgram = ${JSON.stringify(windowsLookupProgram)};\n`,
);
