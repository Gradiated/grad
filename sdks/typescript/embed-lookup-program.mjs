import { writeFile } from "node:fs/promises";
import { lookupProgram } from "./dist/lookup-program.js";

// Store a literal so application loaders cannot inject references to their own helpers.
await writeFile(
  new URL("./dist/lookup-program.js", import.meta.url),
  `export const lookupProgram = ${JSON.stringify(lookupProgram)};\n`,
);
