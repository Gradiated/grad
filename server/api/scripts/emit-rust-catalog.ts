import { mkdir, readFile, writeFile } from "node:fs/promises";
import { parseArgs } from "node:util";
import { parse } from "yaml";

import { createModelCatalog } from "../src/catalog.js";
import { gpuProfile } from "../src/gpu-profile.js";

// This is a build-time snapshot for grad-core. Never incorporate an operator's
// environment or private catalog into a distributable binary.
const { values } = parseArgs({ options: { check: { type: "boolean" } } });
const root = new URL("../../../", import.meta.url);
const fixture = new URL("cli/assets/dev-models.yml", root);
const dev = parse(await readFile(fixture, "utf8"));
const extras =
  dev.services?.["grad-server"]?.environment?.GRAD_EXTRA_MODELS_JSON;
if (typeof extras !== "string" || !extras.trim()) {
  throw new Error(
    "Missing GRAD_EXTRA_MODELS_JSON in cli/assets/dev-models.yml",
  );
}

const builtins = createModelCatalog();
const catalog = createModelCatalog(extras);
const models = catalog.list().map((model) => ({
  ...model,
  dev: !builtins.find(model.id),
  param_billions: catalog.paramCountBillions(model.id),
  chars_per_token: catalog.charsPerToken(model.id),
  profile: gpuProfile(model.id),
}));

const relativePath = "core/data/catalog.json";
const output = new URL(relativePath, root);
const contents = JSON.stringify(models, null, 2) + "\n";
if (values.check) {
  const snapshot = await readFile(output, "utf8").catch(() => "");
  if (snapshot !== contents) {
    console.error(
      `Drift detected in ${relativePath}. Run 'pnpm -C server/api exec tsx scripts/emit-rust-catalog.ts'.`,
    );
    process.exitCode = 1;
  } else {
    console.log(`${relativePath} is up to date.`);
  }
} else {
  await mkdir(new URL("./", output), { recursive: true });
  await writeFile(output, contents);
}
