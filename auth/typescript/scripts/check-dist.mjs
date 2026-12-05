#!/usr/bin/env node
// dist/ is committed, so a git dependency on this package needs no build
// step (pnpm would otherwise run a full `npm install` of the dev toolchain
// for it, and pnpm 10 asks every consumer to allow that build by URL).
// This rebuilds into a temporary directory and fails when dist/ differs.
import { execFileSync } from "node:child_process";
import {
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const pkg = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const out = mkdtempSync(join(process.env.TMPDIR ?? tmpdir(), "auth-dist-"));
const files = (root) =>
  readdirSync(root, { recursive: true })
    .map(String)
    .filter((f) => statSync(join(root, f)).isFile())
    .sort();
try {
  execFileSync(
    process.execPath,
    [
      resolve(pkg, "node_modules/typescript/bin/tsc"),
      "-p",
      "tsconfig.build.json",
      "--outDir",
      out,
    ],
    { cwd: pkg, stdio: "inherit" },
  );
  const want = files(out);
  const have = files(resolve(pkg, "dist"));
  const differs = [
    ...want.filter(
      (f) =>
        !have.includes(f) ||
        readFileSync(join(out, f), "utf8") !==
          readFileSync(resolve(pkg, "dist", f), "utf8"),
    ),
    ...have.filter((f) => !want.includes(f)),
  ];
  if (differs.length) {
    console.error(
      `auth/typescript/dist differs from a fresh build (${differs.join(", ")}): run \`pnpm -C auth/typescript build\` and commit dist/.`,
    );
    process.exit(1);
  }
  console.log(
    `dist/ matches a fresh build (${relative(process.cwd(), out) && want.length} files).`,
  );
} finally {
  rmSync(out, { recursive: true, force: true });
}
