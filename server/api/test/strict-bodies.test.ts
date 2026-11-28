import { readFileSync } from "node:fs";

import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { parse } from "yaml";

import { closest } from "../src/errors.js";
import { makeTestApp, type TestApp } from "./fixtures/app.js";
import { sftRecords } from "./fixtures/worker.js";

type Problem = { code: string; detail: string };

describe("strict request bodies", () => {
  let t: TestApp;

  beforeAll(async () => {
    t = await makeTestApp();
    await t.json("/v1/datasets/support/records", {
      body: { records: sftRecords(20) },
    });
  });

  afterAll(async () => {
    await t.close();
  });

  const plan = (recipe: Record<string, unknown>, extra = {}) =>
    t.json<Problem>("/v1/runs/plan", {
      body: { dataset: "support", name: "support-sft", recipe, ...extra },
    });

  it("refuses a misspelled nested recipe field with its path and the field it meant", async () => {
    const res = await plan({
      kind: "sft",
      model: "test/tiny-qwen3",
      adapter: { kind: "lora", merge_on_exprot: true },
    });

    expect(res.status).toBe(422);
    expect(res.body.code).toBe("unknown_field");
    expect(res.body.detail).toBe(
      "recipe.adapter.merge_on_exprot: unknown field (did you mean 'merge_on_export'?)",
    );
  });

  it("refuses misspelled top-level recipe and body fields, and names a nested field set one level too high", async () => {
    const recipe = await plan({ kind: "sft", ephocs: 2 });
    expect(recipe.status).toBe(422);
    expect(recipe.body.detail).toMatch(
      /^recipe\.ephocs: unknown field \(did you mean 'epochs'\?\)$/,
    );

    const nested = await plan({ kind: "sft", merge_on_export: true });
    expect(nested.body.detail).toBe(
      "recipe.merge_on_export: unknown field (did you mean 'adapter.merge_on_export'?)",
    );

    const body = await plan({ kind: "sft" }, { max_cost: 5 });
    expect(body.body.code).toBe("unknown_field");
    expect(body.body.detail).toBe(
      "max_cost: unknown field (did you mean 'max_cost_usd'?)",
    );

    const far = await plan({ kind: "sft", zzz: 1 });
    expect(far.body.detail).toMatch(
      /^recipe\.zzz: unknown field \(fields here: kind, model, adapter, /,
    );
  });

  it("lists every unknown key of one object, unknown fields first", async () => {
    const res = await t.json<Problem>("/v1/runs/plan", {
      body: { datset: "support", name: "x", recipe: { kind: "sft" } },
    });

    expect(res.status).toBe(422);
    expect(res.body.code).toBe("unknown_field");
    expect(res.body.detail).toMatch(
      /^datset: unknown field \(did you mean 'dataset'\?\); dataset: /,
    );

    const two = await plan({ kind: "sft", ephocs: 2, zzz: 1 });
    expect(two.body.detail).toMatch(
      /^recipe: unknown fields 'ephocs' \(did you mean 'epochs'\?\), 'zzz' \(fields here: kind, /,
    );
  });

  it("is strict on every user config body, including optional-JSON routes", async () => {
    const cases: Array<[string, string, unknown, string]> = [
      [
        "POST",
        "/v1/evals/plan",
        {
          models: ["test/tiny-qwen3"],
          dataset: "support",
          rubric: [{ name: "r", kind: "regex", pattern: "x", flag: "i" }],
        },
        "rubric.0.flag: unknown field (did you mean 'flags'?)",
      ],
      [
        "POST",
        "/v1/datasets/support/filter",
        { scores: { resolved: ">=1" }, created_afer: "2026-01-01" },
        "created_afer: unknown field (did you mean 'created_after'?)",
      ],
      [
        "POST",
        "/v1/datasets/support/imports",
        { source: { kind: "hf", repo: "a/b", colums: {} } },
        "source.colums: unknown field (did you mean 'columns'?)",
      ],
      [
        "POST",
        "/v1/datasets/support/sources",
        { provider: { kind: "langfuse", projet: "p" } },
        "provider.projet: unknown field (did you mean 'project'?)",
      ],
      [
        "POST",
        "/v1/runs/run_missing/resume",
        { max_cost_usd: 5, max_cost: 5 },
        "max_cost: unknown field (did you mean 'max_cost_usd'?)",
      ],
    ];
    for (const [method, path, body, detail] of cases) {
      const res = await t.json<Problem>(path, { method, body });
      expect(res.status, path).toBe(422);
      expect(res.body.code, path).toBe("unknown_field");
      expect(res.body.detail, path).toBe(detail);
    }
  });

  it("still takes free-form maps and every nested recipe field", async () => {
    const res = await t.json<{ resolved_config: { adapter: unknown } }>(
      "/v1/runs/plan",
      {
        body: {
          dataset: "support",
          name: "support-sft",
          recipe: {
            kind: "sft",
            model: "test/tiny-qwen3",
            adapter: { kind: "lora", rank: 8, merge_on_export: true },
            optimizer: { weight_decay: 0.01 },
          },
          split: { strategy: "random", seed: 7 },
        },
      },
    );
    expect(res.status).toBe(200);
    expect(res.body.resolved_config.adapter).toMatchObject({
      merge_on_export: true,
    });

    const dataset = await t.json("/v1/datasets", {
      body: { name: "free-form", metadata: { any: { nested: ["thing"] } } },
    });
    expect(dataset.status).toBe(201);
  });
});

type Schema = Record<string, unknown>;

/** Records and their messages carry user data (OpenAI-style extras, trajectory payloads). */
const LOOSE = new Set(["ChatMessage", "TrajectoryInput", "TrajectoryOutput"]);

describe("the spec", () => {
  const spec = parse(
    readFileSync(
      new URL("../../../spec/openapi.yaml", import.meta.url),
      "utf8",
    ),
  ) as {
    paths: Record<string, Record<string, Schema>>;
    components: { schemas: Record<string, Schema> };
  };

  /** Objects with declared properties that accept undeclared ones, under `schema`. */
  const looseObjects = (
    schema: unknown,
    where: string,
    seen: Set<string>,
  ): string[] => {
    if (Array.isArray(schema)) {
      return schema.flatMap((s, i) => looseObjects(s, `${where}[${i}]`, seen));
    }
    if (!schema || typeof schema !== "object") return [];
    const s = schema as Schema;
    const ref = typeof s.$ref === "string" ? s.$ref.split("/").pop() : null;
    if (ref) {
      if (seen.has(ref) || LOOSE.has(ref)) return [];
      seen.add(ref);

      return looseObjects(spec.components.schemas[ref], ref, seen);
    }
    const own = s.properties && s.additionalProperties !== false ? [where] : [];

    return [
      ...own,
      ...Object.entries(s).flatMap(([k, v]) =>
        k === "additionalProperties" && v === false
          ? []
          : looseObjects(v, `${where}.${k}`, seen),
      ),
    ];
  };

  it("declares every public request body strict, down to its leaves (free-form maps aside)", () => {
    const loose = Object.entries(spec.paths).flatMap(([path, item]) =>
      Object.entries(item).flatMap(([method, op]) =>
        op["x-internal"]
          ? []
          : looseObjects(
              op.requestBody,
              `${method.toUpperCase()} ${path}`,
              new Set(),
            ),
      ),
    );

    expect(loose).toEqual([]);
  });
});

describe("closest", () => {
  it("suggests plausible typos only", () => {
    expect(closest("ephocs", ["epochs", "lr"])).toBe("epochs");
    expect(closest("Merge-On-Export", ["merge_on_export"])).toBe(
      "merge_on_export",
    );
    expect(closest("foo", ["pool", "kind"])).toBeUndefined();
    expect(closest("rank", [["adapter.rank", "rank"] as const, "beta"])).toBe(
      "adapter.rank",
    );
  });
});
