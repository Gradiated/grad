#!/usr/bin/env node
// Copies spec/fixtures/auth/*.json into this package's vectors/auth/ (the
// copy it ships); --check fails when the copy differs from the source.
import {
  readdirSync,
  readFileSync,
  writeFileSync,
  mkdirSync,
  existsSync,
} from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const source = resolve(here, "../../../spec/fixtures/auth");
const target = resolve(here, "../vectors/auth");
const check = process.argv.includes("--check");

const files = readdirSync(source)
  .filter((f) => f.endsWith(".json"))
  .sort();
const shipped = existsSync(target)
  ? readdirSync(target)
      .filter((f) => f.endsWith(".json"))
      .sort()
  : [];
let stale = JSON.stringify(files) !== JSON.stringify(shipped);
mkdirSync(target, { recursive: true });
for (const file of files) {
  const want = readFileSync(resolve(source, file), "utf8");
  const path = resolve(target, file);
  const have = existsSync(path) ? readFileSync(path, "utf8") : null;
  if (have === want) continue;
  stale = true;
  if (!check) writeFileSync(path, want);
}
if (check && stale) {
  console.error(`${target} differs from ${source}: run \`pnpm vectors:sync\`.`);
  process.exit(1);
}
console.log(
  check
    ? "vectors/auth matches spec/fixtures/auth."
    : `synced ${files.length} vector files.`,
);
