// The public agent surface is an allowlist. The OpenAPI operation supplies the
// wire path, input names, schemas and descriptions for both consumers.
const operations = {
  listBaseModels: ["models_list", "models list"],
  listDatasets: ["datasets_list", "datasets list"],
  getDataset: ["datasets_get", "datasets get"],
  createDataset: ["datasets_create", "datasets create"],
  listDatasetRecords: ["datasets_records", "datasets records", { limit: 10 }],
  pushDatasetRecords: ["datasets_push", "datasets push"],
  listImports: ["imports_list", "datasets imports list"],
  getImport: ["imports_get", "datasets imports get"],
  planRun: ["runs_plan", "train --plan"],
  createRun: ["runs_create", "train"],
  listRuns: ["runs_list", "runs list"],
  countRuns: ["runs_count", "runs counts"],
  getRun: ["runs_get", "runs get"],
  listRunMetrics: ["runs_metrics", "runs metrics", { limit: 100 }, "training-curve"],
  listRunEvents: ["runs_events", "runs events", { limit: 25 }],
  listRunExamples: ["runs_examples", "runs examples", { limit: 10 }],
  listRunCheckpoints: ["runs_checkpoints", "runs checkpoints"],
  getCheckpoint: ["checkpoints_get", "checkpoints get"],
  cancelRun: ["runs_cancel", "runs cancel"],
  resumeRun: ["runs_resume", "runs resume"],
  listArtifacts: ["artifacts_list", "artifacts list"],
  getArtifact: ["artifacts_get", "artifacts get"],
  getUsageSummary: ["usage_summary", "usage"],
  planEval: ["evals_plan", "eval --plan"],
  createEval: ["evals_create", "eval"],
  listEvals: ["evals_list", "evals list"],
  getEval: ["evals_get", "evals get"],
  listEvalResults: ["evals_results", "evals results", { limit: 10 }],
  listEvalOutputs: ["evals_outputs", "evals outputs", { limit: 10 }],
  listEvalFailures: ["evals_failures", "evals failures", { limit: 10 }],
  cancelEval: ["evals_cancel", "evals cancel"],
  listTrainers: ["trainers_list"],
  getTrainer: ["trainers_get"],
  listTrainerOps: ["trainers_operations", undefined, { limit: 10 }],
};

const schemaFor = (value, spec, parents = []) => {
  if (Array.isArray(value)) return value.map((item) => schemaFor(item, spec, parents));
  if (value === null || typeof value !== "object") return value;
  if (value.$ref) {
    if (parents.includes(value.$ref)) return { description: "Recursive API value." };
    if (!value.$ref.startsWith("#/components/")) throw new Error(`Unsupported reference ${value.$ref}`);
    const target = value.$ref.slice(2).split("/").reduce((object, key) => object?.[key], spec);
    if (!target) throw new Error(`Unknown reference ${value.$ref}`);
    const { $ref, ...siblings } = value;
    return schemaFor({ ...target, ...siblings }, spec, [...parents, $ref]);
  }
  const schemaMaps = new Set(["properties", "patternProperties", "dependentSchemas", "$defs"]);
  const literalValues = new Set(["default", "enum", "const"]);
  return Object.fromEntries(
    Object.entries(value)
      .filter(([key]) => key !== "example" && key !== "examples")
      .map(([key, item]) => [
        key,
        literalValues.has(key) ? item : schemaMaps.has(key)
          ? Object.fromEntries(Object.entries(item).map(([name, schema]) => [
              name, schemaFor(schema, spec, parents),
            ]))
          : schemaFor(item, spec, parents),
      ]),
  );
};

export const generateAgentTools = (spec) => {
  const available = new Map(
    Object.entries(spec.paths).flatMap(([path, item]) => Object.entries(item)
      .filter(([, operation]) => operation?.operationId)
      .map(([method, operation]) => [operation.operationId, { path, method, operation }])),
  );
  const tools = Object.entries(operations).map(([id, [name, cli, defaults = {}, view]]) => {
    const { path, method, operation } = available.get(id) ?? {};
    if (!path?.startsWith("/v1/") || !["get", "post"].includes(method) || operation["x-internal"]) {
      throw new Error(`Missing public agent operation ${id}`);
    }
    const arguments_ = [];
    const properties = {};
    const required = [];
    const add = (name, field, location, schema, needed) => {
      if (Object.hasOwn(properties, name)) throw new Error(`Duplicate agent input ${id}.${name}`);
      properties[name] = schema;
      arguments_.push({ name, field, location });
      if (needed) required.push(name);
    };
    for (const raw of operation.parameters ?? []) {
      const parameter = schemaFor(raw, spec);
      const { name, in: location, schema, description } = parameter;
      if (["path", "query"].includes(location) || name === "Idempotency-Key") {
        add(name === "Idempotency-Key" ? "idempotency_key" : name, name, location,
          { ...schema, ...(description ? { description } : {}) }, parameter.required);
      } else {
        throw new Error(`Unsupported agent parameter ${id}.${name}`);
      }
    }
    const body = operation.requestBody?.content?.["application/json"]?.schema;
    if (body) {
      const schema = schemaFor(body, spec);
      if (schema.type !== "object" || !schema.properties) throw new Error(`Unexpected agent body for ${id}`);
      for (const [field, property] of Object.entries(schema.properties)) {
        add(field, field, "body", property, schema.required?.includes(field));
      }
    }
    for (const [field, value] of Object.entries(defaults)) {
      const argument = arguments_.find(({ name }) => name === field);
      if (argument?.location !== "query") throw new Error(`Unexpected default ${id}.${field}`);
      properties[field] = { ...properties[field], default: value, description: `Page size, defaults to ${value}.` };
    }
    const readOnly = method === "get" || id === "planRun" || id === "planEval";
    return {
      name: `grad_${name}`,
      title: operation.summary,
      description: operation.description || operation.summary,
      operationId: id,
      ...(cli ? { cli: `grad ${cli}` } : {}),
      ...(view ? { view } : {}),
      method,
      path,
      inputSchema: { type: "object", properties, required, additionalProperties: false },
      arguments: arguments_,
      defaults,
      annotations: {
        readOnlyHint: readOnly,
        destructiveHint: id === "cancelRun" || id === "cancelEval",
        idempotentHint: readOnly,
        openWorldHint: false,
      },
    };
  });
  return JSON.stringify({ version: 1, tools }, null, 2) + "\n";
};
