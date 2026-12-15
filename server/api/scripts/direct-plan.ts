import { readFileSync, writeFileSync } from "node:fs";
import { parse } from "yaml";
import { createModelCatalog } from "../src/catalog.js";
import {
  DatasetRecordSchema,
  PlanRunRequestSchema,
  type DatasetRecord,
} from "../src/contracts.js";
import { issuesOf } from "../src/errors.js";
import { planRun } from "../src/planner.js";

// Use the exact validated rows for both planning and training, even if the input changes.
const directPlan = () => {
  const { request, input, snapshot } = JSON.parse(readFileSync(0, "utf8"));
  const sent = PlanRunRequestSchema.safeParse({ ...request, dataset: "local" });
  if (!sent.success) throw new Error(issuesOf(sent.error));
  if (sent.data.recipe.evals?.length)
    throw new Error(
      "Checkpoint evals need a Grad server. Use the held-out split for direct runs.",
    );
  const records: DatasetRecord[] = [];
  for (const [i, line] of readFileSync(input, "utf8").split("\n").entries()) {
    if (!line.trim()) continue;
    let row: unknown;
    try {
      row = JSON.parse(line);
    } catch {
      throw new Error(`Line ${i + 1}: invalid JSON`);
    }
    const result = DatasetRecordSchema.safeParse(row);
    if (!result.success)
      throw new Error(`Line ${i + 1}: ${issuesOf(result.error)}`);
    records.push(result.data);
  }
  if (!records.length) throw new Error("Dataset has no records");
  const dev = parse(
    readFileSync(
      new URL("../../../cli/assets/dev-models.yml", import.meta.url),
      "utf8",
    ),
  );
  const catalog = createModelCatalog(
    process.env.GRAD_EXTRA_MODELS_JSON ??
      dev.services["grad-server"].environment.GRAD_EXTRA_MODELS_JSON,
  );
  const plan = planRun(sent.data, records, { catalog, datasetVersion: 1 });
  if (snapshot)
    writeFileSync(snapshot, JSON.stringify(records), {
      flag: "wx",
      mode: 0o600,
    });
  console.log(JSON.stringify(plan));
};

try {
  directPlan();
} catch (error) {
  console.error(
    error instanceof Error ? error.message : "Cannot plan local training",
  );
  process.exitCode = 1;
}
